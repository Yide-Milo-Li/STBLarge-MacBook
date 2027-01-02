// Every combination of the switches that overlap the work of a layer-wise prefill, on a converted --write-fixture
// checkpoint: the same output and state as without them, and what a failure leaves behind while a second batch is in
// flight. Dense tiles ahead (STBL_METAL_PREFILL_DENSE_AHEAD) are tested here alone, the others also in
// test_prefill_pipeline.cpp. STBL_METAL_PREFILL_WIDE=1 runs every part with wide tiles, which need the model of
// --write-deep-fixture.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "prefill_switches.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool keeps_prefill_span(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void refused(F call, const std::string &reason) {
    try {
        call();
    } catch (const std::exception &e) {
        require(std::string(e.what()).find(reason) != std::string::npos, e.what());
        return;
    }
    throw std::runtime_error("missing refusal for " + reason);
}

struct Overlap {
    explicit Overlap(unsigned combination) { select_overlap(combination); }
    ~Overlap() { select_overlap(0); }
};

struct Switch {
    const char *name;
    std::optional<std::string> before;
    Switch(const char *name, const char *value) : name(name) {
        if (const char *old = std::getenv(name)) before = old;
        require(!setenv(name, value, 1), "setting a switch");
    }
    ~Switch() { before ? setenv(name, before->c_str(), 1) : unsetenv(name); }
};

// The cases of one part of the test, or with "name:K/N" the K-th of every N, so that several processes can share them.
struct Part {
    unsigned index = 0, count = 1;
    mutable unsigned next = 0;
    bool mine() const { return next++ % count == index; }
};

struct Prompt {
    uint32_t before;  // positions of earlier forwards
    uint32_t count;
    uint64_t budget = 16ull << 20;
};

const Prompt kOneSpan{0, 33};  // five tiles, the fewest that take two batches in a GDN layer

struct Result {
    int next = -1;
    std::vector<uint16_t> logits;
    std::vector<uint8_t> state;
    bool operator==(const Result &o) const { return next == o.next && logits == o.logits && state == o.state; }
};

struct Fixture {
    Dispatcher &device;
    const weights::WeightStore &store;
    const ModelShape &s;
    cache::FaultSource rows;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> decoder;
    DecodeTokenReport report;
    std::string why;
    unsigned overlap = kDense;  // the combination under test

    Fixture(Dispatcher &device, const weights::WeightStore &store, const ModelShape &s) : device(device), store(store), s(s) {}

    void open(bool draft, uint32_t hot = 0) {
        decoder.reset();
        stream.reset();
        rows.disarm();
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.pinned_routes = 2;
        cfg.include_mtp = true;
        cfg.capacity = (2 * kForwardWidth + 2) * s.top_k;
        cfg.sample_store = false;
        require(ExpertStream::open(device, store, cfg, stream, why), why);
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(device, store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 96;
        options.row_fault_source = &rows;
        options.row_wait_ms = 1000;
        options.kv.hot = hot;
        options.kv.directory = std::filesystem::temp_directory_path().string();
        require(Qwen4Decoder::open(device, store, *stream, std::move(staged), options, decoder, why), why);
        if (draft) decoder->attach_mtp(std::make_unique<MtpDecoder>(*decoder, store, reference::MtpConfig{}), false);
    }

    static int token(uint32_t position) { return int((position * position * 7 + position * 3 + 1) % 97); }

    // The prompt of `p` after its earlier positions, from an empty sequence.
    void prefill(const Prompt &p, int &next) {
        int32_t chosen[kForwardWidth];
        for (uint32_t at = 0; at < p.before;) {
            int64_t block[kForwardWidth];
            const uint32_t n = std::min(p.before - at, kForwardWidth);
            for (uint32_t j = 0; j < n; ++j) block[j] = token(at + j);
            require(decoder->forward(block, n, chosen, report, why), why);
            at += n;
        }
        std::vector<int> tokens(p.count);
        for (uint32_t j = 0; j < p.count; ++j) tokens[j] = token(p.before + j);
        require(layer_prefill(*decoder, tokens.data(), p.count, p.budget, next, report), "unexpected prefill fallback");
    }

    Result run(const Prompt &p) { return run(p, overlap); }
    Result run(const Prompt &p, unsigned combination) {
        Overlap on(combination);
        Result r;
        prefill(p, r.next);
        r.logits.assign(decoder->logits(), decoder->logits() + s.vocab);
        r.state.resize(decoder->state_size());
        require(decoder->save_state(r.state.data(), r.state.size()) == r.state.size(), "short save");
        decoder->restart();
        return r;
    }

    // `leased`: a batch without a completion read the experts of one lease, so exactly those slots are withdrawn.
    void idle(bool leased = false) {
        auto &c = stream->cache();
        c.drain();
        const auto quarantined = c.stats().quarantined_slots;
        require(leased ? quarantined && quarantined <= s.experts : !quarantined,
                leased ? "a lost batch gave its slots back" : "an idle lease was quarantined");
        for (uint32_t i = 0; i < c.config().capacity; ++i) require(!c.slot(i).pins, "a failed pass still pins a slot");
    }
};

// Counts the batches that complete with another one in flight behind them. The decoder calls the hooks with the
// same numbers for a pass that is repeated.
struct Completions {
    Fixture &f;
    uint32_t count = 0, ahead = 0;
    std::vector<uint32_t> followed;
    // The batches to fail: those with another one behind them, or some of all if nothing overlaps.
    std::vector<uint32_t> targets() const {
        return followed.empty() ? std::vector<uint32_t>{0, count / 3, count / 2, count - 1} : followed;
    }
    explicit Completions(Fixture &f) : f(f) {}
    bool operator()() {
        const bool more = f.report.batches_ahead > ahead;
        ahead = f.report.batches_ahead;
        if (more) followed.push_back(count);
        ++count;
        return more;
    }
};

// Whether two GDN layers in a row can lend the memory of wide tiles.
bool has_wide(const ModelShape &s) {
    const auto plain = [&](uint32_t i) { return i < s.qsa.size() && !s.qsa[i] && i != s.ple_layer; };
    for (uint32_t i = 0; i < s.qsa.size(); ++i)
        if (plain(i) && plain(i + 1)) return true;
    return false;
}

// The wide tiles of a prompt: every 16 positions of a span, in a QSA layer from the start of an index group on, and
// there only if the device selects.
uint32_t wide_tiles(const ModelShape &s, const Prompt &p, uint32_t capacity, bool compact) {
    uint32_t tiles = 0;
    for (uint32_t at = 0; at < p.count; at += capacity) {
        const uint32_t n = std::min(capacity, p.count - at), open = (p.before + at) % s.index_ratio;
        const uint32_t lead = open ? std::min(kForwardWidth - open, n) : 0;
        for (uint32_t layer = 0; layer < s.qsa.size(); ++layer) {
            if (layer == s.ple_layer || (s.qsa[layer] && !compact)) continue;
            tiles += (s.qsa[layer] ? n - lead : n) / kWideWidth;
        }
    }
    return tiles;
}

void check_parity(Fixture &f, const Part &part, bool compact) {
    f.open(true);
    const bool deep = has_wide(f.s);  // with memory for more tiles in a batch
    // One span or several of 16 positions, more than one block of a reduction, and a start inside an index group.
    for (const Prompt &p : {Prompt{0, 9}, Prompt{0, 41, 1300000}, Prompt{3, 30}, Prompt{5, 27, 1300000}, Prompt{2, 70}}) {
        if (!part.mine()) continue;
        const auto name = std::to_string(p.before) + "+" + std::to_string(p.count);
        const auto expected = f.run(p, 0);
        const auto before = f.report;
        require(!before.batches_ahead && !before.wide_tiles, "the switch is off");
        for (const bool wide : {false, true}) {
            Switch on("STBL_METAL_PREFILL_WIDE", wide ? "1" : "0");
            require(f.run(p) == expected, "other prediction, logits or state for " + name + (wide ? " in wide tiles" : ""));
            const auto &now = f.report;
            const uint32_t tiles = wide && deep && f.overlap & kDense ? wide_tiles(f.s, p, now.span_capacity, compact) : 0;
            require(now.wide_tiles == tiles, std::to_string(now.wide_tiles) + " wide tiles in place of " + std::to_string(tiles) + " for " + name);
            require(now.prefill_spans == before.prefill_spans && now.span_capacity == before.span_capacity &&
                    now.span_bytes == before.span_bytes, "another span for " + name);
            require(now.hits + now.demand_misses == before.hits + before.demand_misses, "other lookups for " + name);
            require(f.overlap & kDense ? now.batches < before.batches : now.batches == before.batches, "other batches for " + name);
            // The five tiles of 33 positions are the first that need two batches in a GDN layer.
            require(f.overlap & (kDense | kExperts) ? now.batches_ahead || ((deep || !compact) && p.count < 33) || now.span_capacity == 16
                                                    : !now.batches_ahead, "no batch ran ahead for " + name);
            std::cout << "PASS " << overlap_name(f.overlap) << ", " << name << " positions" << (compact ? ", device selection" : "") << ", "
                      << now.prefill_spans << " spans, batches " << before.batches << " -> " << now.batches << ", ahead "
                      << now.batches_ahead << ", wide tiles " << now.wide_tiles << std::endl;
        }
    }
    for (const char *name : {"STBL_METAL_PREFILL_PIPELINE", "STBL_METAL_PREFILL_BATCH_SWIGLU", "STBL_METAL_PREFILL_RETAIN"}) {
        if (!part.mine()) continue;
        Switch on(name, "1");
        const auto expected = f.run(kOneSpan, 0);
        require(f.run(kOneSpan) == expected, std::string("other result with ") + name);
        require(f.report.batches_ahead || !(f.overlap & (kDense | kExperts)), std::string("no batch ran ahead with ") + name);
        std::cout << "PASS " << overlap_name(f.overlap) << ", " << name << ", ahead " << f.report.batches_ahead << std::endl;
    }
}

Completions completions(Fixture &f) {
    Completions all(f);
    f.decoder->set_wait_fault([&](auto, auto) { return all(), true; });
    f.run(kOneSpan);
    f.decoder->set_wait_fault({});
    require(all.followed.empty() != bool(f.overlap & (kDense | kExperts)), "wrong number of batches in flight together");
    return all;
}

// Every batch of a pass fails once, so none can end in an error that goes unnoticed. The pass has to wait for the
// batch behind it: a restart clears the state that it writes, and the next pass uses the same memory.
void check_errors(Fixture &f, const Part &part) {
    const Prompt &p = kOneSpan;
    f.open(false);
    const auto expected = f.run(p, 0);
    const auto all = completions(f);
    uint32_t failed = 0;
    for (uint32_t at = 0; at < all.count; ++at) {
        if (!part.mine()) continue;
        uint32_t batch = 0;
        f.decoder->set_device_fault([&](auto, auto) { return batch++ == at; });
        int next;
        {
            Overlap on(f.overlap);
            refused([&] {
                f.prefill(p, next);
                require(batch > at, "the fault was never injected");
            }, "GPU reported an error");
        }
        f.decoder->set_device_fault({});
        require(!DecoderFaultTest::keeps_prefill_span(*f.decoder) && !f.decoder->position(), "a GPU error kept the span or the position");
        f.idle();
        f.decoder->restart();
        // The next failing pass shows a batch that still ran as well. Compare after some of them.
        if (!(failed++ % 4)) require(f.run(p) == expected, "the pass after a GPU error in batch " + std::to_string(at) + " differs");
    }
    require(f.run(p) == expected, "the pass after the GPU errors differs");
    std::cout << "PASS " << overlap_name(f.overlap) << ", GPU errors in " << failed << " of " << all.count << " batches" << std::endl;
}

// Out of memory at any point. Before the pass begins, the prompt can still run in chunks.
void check_memory(Fixture &f) {
    const Prompt &p = kOneSpan;
    f.open(false);
    const auto expected = f.run(p, 0);
    uint32_t failed = 0, fallbacks = 0, lost = 0;
    for (uint32_t i = 0; i < 4000; i += i < 40 ? 1 : i < 400 ? 37 : 451) {
        std::vector<int> tokens(p.count);
        for (uint32_t j = 0; j < p.count; ++j) tokens[j] = Fixture::token(j);
        Overlap on(f.overlap);
        int next;
        allocations_left = i;
        try {
            fallbacks += !layer_prefill(*f.decoder, tokens.data(), p.count, p.budget, next, f.report);
        } catch (const std::exception &) {
            ++failed;
        }
        allocations_left = -1;
        if (DecoderFaultTest::keeps_prefill_span(*f.decoder)) {
            // A wait that runs out of memory counts as lost. Only the simulated device allocates there.
            ++lost;
            refused([&] { f.decoder->restart(); }, "not reported");
            f.open(false);
            continue;
        }
        f.idle();
        f.decoder->restart();
    }
    require(failed > lost && fallbacks, "no allocation failed");
    require(f.run(p) == expected, "a pass without memory changed the next one");
    std::cout << "PASS " << overlap_name(f.overlap) << ", " << failed << " passes without memory, " << lost << " in a wait, and " << fallbacks << " fallbacks" << std::endl;
}

// A logit that is not finite shows after the next tiles are in flight.
void check_logit(Fixture &f) {
    f.open(false);
    const auto expected = f.run(kOneSpan, 0);
    for (const uint32_t layer : {0u, uint32_t(f.s.qsa.size()) - 1}) {
        const auto &router = f.decoder->router(layer).weights;
        auto *row = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(router.weights->contents()) + router.weights_slice.offset_bytes);
        const auto old = row[0];
        row[0] = 0x7fc0;
        int next;
        {
            Overlap on(f.overlap);
            refused([&] { f.prefill(kOneSpan, next); }, "route select: ");
        }
        row[0] = old;
        f.idle();
        f.decoder->restart();
        require(f.run(kOneSpan) == expected, "the pass after a bad logit differs");
    }
    std::cout << "PASS " << overlap_name(f.overlap) << ", a logit that is not finite" << std::endl;
}

// A completion that is not reported, or a wait that throws. The batch may still run, so the span and the
// decoder's buffers are never used again.
void check_lost(Fixture &f, const Part &part) {
    f.open(false);
    const auto all = completions(f);
    const auto targets = all.targets();
    for (const uint32_t at : {targets.front(), targets[targets.size() / 3], targets[targets.size() / 2], targets.back()}) {
        for (bool throws : {false, true}) {
            if (!part.mine()) continue;
            f.open(false);
            uint32_t batch = 0, routed = 0;  // expert batches in flight
            bool leased = false;
            f.decoder->set_commit_hook([&](auto, auto, auto, const auto &) { ++routed; });
            f.decoder->set_wait_fault([&](auto, auto) {
                const bool experts = routed;
                if (experts) --routed;
                if (batch++ != at) return true;
                leased = experts;
                if (throws) throw std::runtime_error("lost wait");
                return false;
            });
            Overlap on(f.overlap);
            int next;
            refused([&] { f.prefill(kOneSpan, next); }, throws ? "lost wait" : "completion was not reported");
            require(DecoderFaultTest::keeps_prefill_span(*f.decoder), "a lost batch freed the span");
            f.idle(leased);
            refused([&] { f.decoder->restart(); }, "not reported");
        }
    }
    std::cout << "PASS " << overlap_name(f.overlap) << ", lost completions" << std::endl;
}

// The rows of a span are read ahead, those of the second one while the first is still running.
void check_rows(Fixture &f, const Part &part) {
    f.open(false);
    uint64_t late = 0;  // milliseconds
    // restart() gives a late row as long as a tile does. Here a row can take longer.
    const auto restart = [&] {
        for (uint64_t i = 0;; ++i) {
            try {
                return f.decoder->restart();
            } catch (const std::exception &e) {
                if (i == late / f.decoder->config().row_wait_ms + 60 || std::string(e.what()).find("still runs") == std::string::npos) throw;
            }
        }
    };
    const Prompt p{0, 25, 1300000};
    const auto expected = f.run(p, 0);
    require(f.report.prefill_spans > 1 && f.report.span_capacity == 16, "expected spans of 16 positions");
    // Long enough for a row to be late wherever a pass needs it, also on a slow simulator.
    late = f.decoder->config().row_wait_ms + 1000 + uint64_t(f.report.wall_us * 2e-3);
    std::vector<int64_t> text(p.count);
    for (uint32_t j = 0; j < p.count; ++j) text[j] = Fixture::token(j);
    const auto arm = [&](uint32_t position, bool ngram, cache::ReadFaultKind kind, uint64_t arg = 0) {
        engine::RowRead reads[kTokenRows];
        int64_t ids[kNgramRows];
        uint16_t unused[1];
        ModelShape s = f.s;
        require(plan_token_rows(s, f.decoder->row_sources(), text.data(), position, unused, unused, reads, ids, f.why), f.why);
        const auto &r = reads[ngram ? 1 : 0];
        constexpr uint64_t block = engine::RowReader::kBlock;
        f.rows.arm({kind, r.file, r.offset / block * block, block, arg, 1});
    };
    // Rows of the fixture share blocks. So a fault for the second span is armed once the n-gram layer has run for the
    // first one, which then has all of its rows, and just before the reads for the second one begin.
    int routed = 0;  // expert batches in flight
    const auto arm_second = [&](bool ngram, cache::ReadFaultKind kind, uint64_t arg, std::function<bool(uint32_t)> then) {
        f.decoder->set_commit_hook([&](auto, auto, auto, const auto &) { ++routed; });
        f.decoder->set_device_fault([&, ngram, kind, arg, then, armed = false](auto, uint32_t layer) mutable {
            const bool dense = !routed;
            if (routed) --routed;
            if (armed) return then(layer);
            if (dense && layer == f.s.ple_layer) arm(20, ngram, kind, arg), armed = true;
            return false;
        });
    };
    const auto disarm = [&] {
        f.rows.disarm();
        routed = 0;
        f.decoder->set_commit_hook({});
        f.decoder->set_device_fault({});
    };
    const auto never = [](uint32_t) { return false; };
    int next;
    for (const bool second : {false, true}) {
        for (bool ngram : {false, true}) {
            if (!part.mine()) continue;
            Overlap on(f.overlap);
            if (second) arm_second(ngram, cache::ReadFaultKind::kError, 0, never);
            else arm(9, ngram, cache::ReadFaultKind::kError);
            refused([&] { f.prefill(p, next); }, "rows: ");
            require(f.rows.fired() == 1 && !f.decoder->position(), "missing row fault");
            disarm();
            f.decoder->restart();

            // The row lands after the pass has given up on it, in memory that the next pass uses.
            if (second) arm_second(ngram, cache::ReadFaultKind::kStall, late, never);
            else arm(9, ngram, cache::ReadFaultKind::kStall, late);
            refused([&] { f.prefill(p, next); }, "rows timed out");
            const auto landed = f.decoder->row_stats().rows;
            restart();
            require(f.decoder->row_stats().rows > landed, "restart did not wait for a late row");
            disarm();
            require(f.run(p) == expected, "the pass after a late row differs");
        }
    }

    std::cout << "PASS " << overlap_name(f.overlap) << ", rows failed and late" << std::endl;
    if (!(f.overlap & kDense) || !part.mine()) return;
    // The pass fails for another reason while rows of the next span are still being read.
    arm_second(true, cache::ReadFaultKind::kStall, late, [&](uint32_t) { return f.rows.wait_fired(1, 2000); });
    {
        Overlap on(f.overlap);
        refused([&] { f.prefill(p, next); }, "GPU reported an error");
    }
    const auto landed = f.decoder->row_stats().rows;
    restart();
    const auto ended = f.decoder->row_stats().rows;
    require(ended > landed, "restart did not wait for the rows of the next span");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    require(f.decoder->row_stats().rows == ended, "a row landed after the restart");
    disarm();
    require(f.run(p) == expected, "the pass after rows of the next span differs");
    std::cout << "PASS " << overlap_name(f.overlap) << ", rows read ahead and abandoned" << std::endl;
}

// Once the window moves rows to the file, each tile needs the host again.
void check_window(Fixture &f, const Part &part) {
    for (const Prompt &p : {Prompt{0, 33}, Prompt{7, 34, 1300000}}) {
        if (!part.mine()) continue;
        f.open(true);
        const auto expected = f.run(p, 0);
        f.open(true, 20);
        Overlap on(f.overlap);
        Result r;
        f.prefill(p, r.next);
        require(f.decoder->kv_stats()[1] && (f.report.batches_ahead || !(f.overlap & (kDense | kExperts))), "the window was not crossed, or nothing ran ahead");
        r.logits.assign(f.decoder->logits(), f.decoder->logits() + f.s.vocab);
        r.state.resize(f.decoder->state_size());
        require(f.decoder->save_state(r.state.data(), r.state.size()) == r.state.size(), "short save");
        require(r == expected, "other prediction, logits or state with a window");
    }
    std::cout << "PASS " << overlap_name(f.overlap) << ", tiered KV" << std::endl;
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc >= 5, "usage: test_prefill_ahead kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT [PART...]");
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
    for (const char *name : {"STBL_METAL_PREFILL_PIPELINE", "STBL_METAL_PREFILL_BATCH_SWIGLU", "STBL_METAL_PREFILL_RETAIN"}) unsetenv(name);

    const auto part = [&](const std::string &name) -> std::optional<Part> {
        if (argc == 5) return Part{};
        for (int i = 5; i < argc; ++i) {
            const std::string arg = argv[i];
            Part p;
            if (arg == name) return p;
            if (arg.rfind(name + ":", 0) == 0 && std::sscanf(arg.c_str() + name.size(), ":%u/%u", &p.index, &p.count) == 2 && p.count) return p;
        }
        return std::nullopt;
    };
    Fixture fixture(*device, *store, s);
    const auto combinations = overlap_combinations();
    // Without these kernels the host selects the key groups of a QSA layer, tile by tile.
    for (const unsigned overlap : combinations) {
        fixture.overlap = overlap;
        if (const auto p = part("host")) check_parity(fixture, *p, false);
    }
    const std::string shaders(argv[3], std::string(argv[3]).find_last_of('/') + 1);
    if (!device->load_library(kCompactLibrary, shaders + "kernels_qwen4_compact.metal", err) ||
        !device->load_library(kTieredLibrary, shaders + "kernels_qwen4_tiered.metal", err)) throw std::runtime_error(err.format());
    for (const unsigned overlap : combinations) {
        fixture.overlap = overlap;
        if (const auto p = part("device")) check_parity(fixture, *p, true);
        if (const auto p = part("errors")) check_errors(fixture, *p);
        if (part("memory")) check_memory(fixture);
        if (part("logit")) check_logit(fixture);
        if (const auto p = part("lost")) check_lost(fixture, *p);
        if (const auto p = part("rows")) check_rows(fixture, *p);
        if (const auto p = part("window")) check_window(fixture, *p);
    }
    std::cout << "PASS overlapping work of a layer-wise prefill\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
