// Faults and lease lifetime on a converted --write-fixture checkpoint.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/prefill_batch.h"
#include "models/qwen4_moe/metal/reference/prefill.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool keeps_prefill_span(const Qwen4Decoder &d) { return d.uncertain_prefill_.valid(); }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

void check_retention_budget(const ModelShape &s, RoutedShape routed, cache::CacheConfig config) {
    constexpr char retain[] = "STBL_METAL_PREFILL_RETAIN";
    constexpr char limit[] = "STBL_METAL_LAYER_PREFILL_BYTES";
    require(!setenv("STBL_METAL_LAYER_PREFILL", "1", 1), "enable layer prefill");
    for (bool mtp : {false, true}) {
        config.mtp_layers = mtp;
        config.prefetch_round = 0;
        require(!setenv(limit, "67108864", 1) && !setenv(retain, "0", 1), "set prefill budget");
        const uint64_t span = layer_prefill_max_bytes(s, routed, 17);
        const auto extra = [&] { return layer_prefill_retention_bytes(config, s.top_k, span); };
        const uint64_t table = 8ull * (s.qsa.size() + mtp) * s.experts + 4ull * config.capacity;
        require(span && !extra() && !layer_prefill_max_bytes(s, routed, kForwardWidth), "control span budget");
        require(!setenv(retain, "1", 1), "enable retention");
        require(extra() == table && !layer_prefill_retention_bytes(config, s.top_k, 0), "short-context retention budget");
        require(!setenv(limit, std::to_string(span + table - 1).c_str(), 1) && extra() == table - 1,
                "retention exceeded the span limit");
        config.prefetch_round = s.top_k;
        require(!extra(), "prefetch charged for disabled retention");
    }
}

// The device's default decides for switches that are unset or empty, and a set switch overrides it either way.
void check_switch_defaults(const ModelShape &s, RoutedShape routed, cache::CacheConfig config) {
    constexpr char layers[] = "STBL_METAL_LAYER_PREFILL", retain[] = "STBL_METAL_PREFILL_RETAIN";
    config.prefetch_round = 0;
    require(!unsetenv("STBL_METAL_LAYER_PREFILL_BYTES"), "clear prefill budget");
    const auto budget = [&](bool on) { return layer_prefill_max_bytes(s, routed, 17, false, on); };
    const auto table = [&](bool on) { return layer_prefill_retention_bytes(config, s.top_k, 1, on); };
    for (const char *unset : {static_cast<const char *>(nullptr), ""}) {
        for (const char *name : {layers, retain}) require(!(unset ? setenv(name, unset, 1) : unsetenv(name)), "clear a switch");
        require(layer_prefill_budget(true) == 64ull << 20 && budget(true) && table(true), "the default did not turn prefill on");
        require(!layer_prefill_budget() && !budget(false) && !table(false), "prefill is on without a default");
    }
    require(!setenv(layers, "0", 1) && !setenv(retain, "0", 1), "turn prefill off");
    require(!layer_prefill_budget(true) && !budget(true) && !table(true), "0 did not override the default");
    require(!setenv(layers, "1", 1) && !setenv(retain, "1", 1), "turn prefill on");
    require(layer_prefill_budget(false) && budget(false) && table(false), "1 did not override the default");
}

// The table of the reads ahead is part of what the span may take, so the slots are sized for both.
void check_reads_budget(const ModelShape &s, RoutedShape routed) {
    constexpr char reads[] = "STBL_METAL_PREFILL_READS_AHEAD", limit[] = "STBL_METAL_LAYER_PREFILL_BYTES";
    const char *was = std::getenv(reads);
    const std::string before = was ? was : "";
    const auto bytes = [&](const char *on) {
        require(!setenv(reads, on, 1), "select reads ahead");
        return layer_prefill_max_bytes(s, routed, 17, false, true);
    };
    const uint64_t span = bytes("0"), table = bytes("1") - span;
    require(table >= 64 * s.experts && table <= 256 * s.experts, "wrong charge for reads ahead");
    require(!unsetenv(reads) && layer_prefill_max_bytes(s, routed, 17, false, true) == span + table &&
                layer_prefill_max_bytes(s, routed, 17, false, false) == span, "reads ahead did not follow the default");
    require(!setenv(limit, std::to_string(span + table - 1).c_str(), 1) && bytes("1") == span + table - 1,
            "reads ahead exceeded the span limit");
    require(!unsetenv(limit) && !setenv(reads, before.c_str(), 1), "restore the switches");
}

void check_exception_prefix(const weights::WeightStore &store, const ExpertStream &stream, bool mtp) {
    const auto &es = store.catalog().expert_store;
    const auto &draft = es.layers.back();
    require(draft.group == weights::ExpertGroup::kMtp && draft.esc_n > 0, "fixture needs a nonempty MTP suffix");
    const auto &catalog = stream.catalog();
    const uint64_t end = mtp ? es.esc_total : draft.esc_first;
    const uint64_t guard = exception_list_guard_bytes(stream.config().shape);
    require(!stream.slot_exceptions(), "expected one exception list");
    require(catalog.exception_bytes() == end && stream.exceptions().bytes() == end + guard,
            "wrong exc.bin prefix or buffer size");
    const auto *data = static_cast<const uint8_t *>(stream.exceptions().contents());
    require(std::all_of(data + end, data + end + guard, [](uint8_t b) { return b == 0; }), "nonzero exception guard");

    // The last expert in each layer keeps both absolute index.bin offsets, even at the cut before MTP.
    for (const auto &layer : es.layers) {
        const bool draft_layer = layer.group == weights::ExpertGroup::kMtp;
        const auto *entry = catalog.entry({draft_layer ? 1u : 0u, layer.group_layer, es.experts - 1});
        if (draft_layer && !mtp) {
            require(!entry, "disabled MTP expert is still addressable");
            continue;
        }
        require(entry, "missing last expert");
        const size_t first = ((size_t{layer.manifest_ordinal} + 1) * es.experts - 1) * es.blocks;
        for (uint32_t b = 0; b < cache::kSlotBlocks; ++b) {
            const auto &index = es.index_entries.at(first + b);
            const auto &block = entry->blocks[b];
            require(block.exception_base == index.first && block.exception_length == index.esc, "exception cursor changed");
        }
        const uint64_t limit = layer.esc_first + layer.esc_n;
        uint8_t tail[64];
        require(limit >= sizeof tail && limit <= end, "layer tail outside the enabled prefix");
        weights::Error err;
        if (!store.read_into({catalog.exception_file(), limit - sizeof tail, sizeof tail}, tail, sizeof tail, err))
            throw std::runtime_error(err.format());
        require(!std::memcmp(data + limit - sizeof tail, tail, sizeof tail), "loaded exception tail differs from exc.bin");
    }
}

// The smaller place is the default, and a budget chooses by the slots it leaves.
void check_exception_place(const Dispatcher &device, const weights::WeightStore &store, ExpertStreamConfig config) {
    std::unique_ptr<ExpertStream> stream;
    std::string why;
    config.exceptions = ExceptionPlace::kAuto;
    require(ExpertStream::open(device, store, config, stream, why), why);
    const auto &catalog = stream->catalog();
    const uint64_t area = catalog.side_bytes(), list = catalog.exception_bytes() + exception_list_guard_bytes(config.shape);
    require(area && stream->slot_exceptions() == (config.capacity * area < list), "the larger exception place was chosen");
    require(stream->exceptions().bytes() == std::min(config.capacity * area, list), "wrong exception buffer size");

    const uint32_t all = (catalog.layers() + catalog.mtp_layers()) * catalog.experts();
    for (const bool roomy : {false, true}) {
        config.capacity = all;
        const uint64_t slots = roomy ? all : list / area - 1;
        cache::CacheBudget budget;
        budget.available = slots * (catalog.slot_bytes() + area) + list;
        budget.pending = roomy ? 0 : list;
        const uint64_t pending = budget.pending;
        uint64_t planned = 1;
        require(ExpertStream::open(device, store, config, stream, why, &budget,
                                   [&](const cache::CacheConfig &cc, uint64_t bytes) {
                                       planned = bytes;
                                       require(cc.slot_cost() == catalog.slot_bytes() + (bytes ? 0 : area), "wrong slot cost");
                                   }), why);
        require(stream->slot_exceptions() == !roomy && planned == (roomy ? list : 0) && budget.pending == pending + planned &&
                stream->config().capacity == slots, "the budget and the exception place disagree");
    }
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

std::vector<uint8_t> save(Qwen4Decoder &d) {
    std::vector<uint8_t> blob(d.state_size());
    require(d.save_state(blob.data(), blob.size()) == blob.size(), "short save");
    return blob;
}

const std::vector<int> kPrompt{1, 7, 3, 11, 12, 1, 20, 14, 9};  // one tile and one position

void feed(Qwen4Decoder &d, size_t first, uint32_t count) {
    const std::vector<int64_t> input(kPrompt.begin(), kPrompt.end());
    int32_t chosen[kForwardWidth];
    DecodeTokenReport report;
    std::string why;
    require(d.forward(input.data() + first, count, chosen, report, why), why);
}

// The decoder's clock advances one second a reading, so each flush takes one.
void check_flush_charge(Qwen4Decoder &d, MtpDecoder &head) {
    // The average of the flushes the rule was charged, after a draft at the next position.
    // A second per verified position makes any proposal a loss, so no expert is read.
    const auto charged = [&] {
        std::string why;
        require(d.commit(why), why);
        const engine::VerifyPrice price{0, 1, 0};
        require(head.draft(d.history(), 5, &price).empty(), "a losing draft was proposed");
        const auto image = save(d);
        double average;
        std::memcpy(&average, image.data() + image.size() - sizeof(uint32_t) - sizeof(engine::DraftRule::Saved), sizeof average);
        return average;
    };
    std::string why;
    feed(d, 0, kForwardWidth);
    feed(d, kForwardWidth, 1);
    require(charged() == 0.1, "a draft was not charged for the block it folded");
    d.restart();
    DecodeTokenReport report;
    int next;
    require(layer_prefill(d, kPrompt.data(), kPrompt.size(), 4ull << 20, next, report), "unexpected prefill fallback");
    require(charged() == 0, "the first draft was charged for a flush of the prompt");
    // The second block flushed the first. Dropping it whole leaves the draft no flush.
    feed(d, 0, 2);
    feed(d, 2, 2);
    require(d.rollback(0, why), why);
    require(charged() == 0, "a draft was charged for the flush of the block before");
    d.restart();
}

// The draft fails after its commit, so no path has a flush that would report it.
void check_failed_draft(Qwen4Decoder &d, MtpDecoder &head, cache::FaultSource &faults) {
    feed(d, 0, kForwardWidth);
    const auto session = save(d);
    const auto history = d.history();
    constexpr int anchor = 5;
    const auto &table = d.row_sources().embedding;
    const uint64_t block = engine::RowReader::kBlock, row = table.offset + anchor * d.shape().hidden * 2ull;
    faults.arm({cache::ReadFaultKind::kError, table.file_id, row / block * block, block, 0, 1});
    refused([&] { head.draft(history, anchor, nullptr); }, "MTP embedding");
    faults.disarm();

    const int64_t input[] = {9, 25};
    int32_t chosen[2];
    int next;
    DecodeTokenReport report;
    std::string why;
    const auto stopped = [&](const char *path) {
        require(why.find("MTP failed") != std::string::npos && d.position() == history.size() && d.history() == history,
                std::string(path) + " went on after its MTP layer failed: " + why);
        why.clear();
    };
    // First, so that the later refusals also show that it left the main decoder usable.
    refused([&] { layer_prefill(d, kPrompt.data(), kPrompt.size(), 4ull << 20, next, report); }, "MTP failed");
    require(!d.step(input[0], chosen[0], report, why), "step accepted a token without its MTP layer");
    stopped("step");
    require(!d.forward(input, 2, chosen, report, why), "forward accepted tokens without its MTP layer");
    stopped("forward");
    require(!Qwen4Decoder::PromptPrefix(d).forward(input, 2, report, why), "a prompt went on without its MTP layer");
    stopped("prompt prefix");
    require(!d.commit(why), "commit accepted a failed MTP layer");
    stopped("commit");
    d.load_state(session.data(), session.size());
    require(save(d) == session, "load did not recover a failed draft");
    feed(d, kForwardWidth, 1);
    d.restart();
}

// Regression: a row of a flushed block misses its deadline and the allocation after that fails. The
// row still lands in the draft layer's buffer, so a restart has to wait for it all the same.
void check_late_successor(Qwen4Decoder &d, cache::FaultSource &faults) {
    using Clock = std::chrono::steady_clock;
    const std::chrono::milliseconds wait(d.config().row_wait_ms), stall = wait * 3 / 2;
    const auto &table = d.row_sources().embedding;
    const uint64_t block = engine::RowReader::kBlock, row = table.offset + kPrompt[1] * d.shape().hidden * 2ull;
    std::string why;
    // The first allocations belong to the row request. Skip the ones that fail before its deadline.
    for (unsigned i = 0;; ++i) {
        require(i < 100, "no allocation follows the missed deadline");
        feed(d, 0, kForwardWidth);
        faults.arm({cache::ReadFaultKind::kStall, table.file_id, row / block * block, block, uint64_t(stall.count()), 1});
        const auto start = Clock::now();
        allocations_left = i;
        const bool ok = d.commit(why);
        allocations_left = -1;
        const bool late = Clock::now() - start >= wait;
        require(!ok && why.find("draft flush") != std::string::npos, "a flush went on without memory: " + why);
        d.restart();
        faults.disarm();
        if (!late) continue;
        require(Clock::now() - start >= stall, "restart did not wait for a late row of the draft layer");
        return;
    }
}

void check(Qwen4Decoder &d, Dispatcher &device, ExpertStream &stream, cache::FaultSource &faults,
           cache::FaultSource &expert_faults) {
    constexpr uint32_t n = 13;
    int tokens[n] = {1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 19, 0, 4};
    constexpr uint64_t budget = 4ull << 20;
    DecodeTokenReport report;
    std::string why;
    int next = -1;
    const auto run = [&] {
        require(layer_prefill(d, tokens, n, budget, next, report, 1), "unexpected prefill fallback");
    };
    const auto no_pins = [&] {
        stream.cache().drain();
        for (uint32_t i = 0; i < stream.config().capacity; ++i)
            require(!stream.cache().slot(i).pins, "a completed batch still pins a slot");
    };

    int32_t chosen[kForwardWidth];
    int64_t input[n];
    std::copy_n(tokens, n, input);
    require(d.forward(input, 2, chosen, report, why), why);
    require(!layer_prefill(d, tokens, n, 1, next, report), "insufficient budget accepted");
    require(!layer_prefill(d, tokens, n, budget, next, report, 0), "empty slot pool accepted");
    tokens[n - 1] = -1;
    refused(run, "token out of range");
    tokens[n - 1] = input[n - 1];
    require(d.rollback(0, why), "preflight changed the pending suffix");
    require(d.forward(input, kForwardWidth, chosen, report, why), why);
    require(d.forward(input + kForwardWidth, n - kForwardWidth, chosen, report, why), why);
    const int expected = chosen[n - kForwardWidth - 1];
    const auto state = save(d);
    d.restart();

    const char *option = "STBL_METAL_PREFILL_BATCH_SWIGLU";
    const char *value = std::getenv(option);
    const bool packed = value && !std::strcmp(value, "1");
    DecodeTokenReport control;
    if (packed) {
        // A failed reservation must leave a pending verification block reversible.
        require(d.forward(input, 2, chosen, report, why), why);
        allocations_left = 0;
        const bool started = layer_prefill(d, tokens, n, budget, next, report, 1);
        allocations_left = -1;
        require(!started && d.rollback(0, why), "allocation failure consumed the pending block");
        d.restart();

        require(!setenv(option, "01", 1), "cannot select the control");
        run();
        control = report;
        require(next == expected && save(d) == state, "control changed state");
        d.restart();
        require(!setenv(option, "1", 1), "cannot enable batched SwiGLU");
        const auto &s = d.shape();
        const size_t jobs = kForwardWidth * s.top_k;
        const size_t bytes = control.span_bytes - (n * s.top_k - jobs) * 6ull * s.inter;
        const size_t host = s.experts * (sizeof(reference::prefill::Group) + sizeof(reference::PrefillSlot)) +
                            jobs * sizeof(PrefillJob) + n * (sizeof(RouteSelection) + s.top_k * sizeof(ForwardExpert::Pair));
        // With 13 positions both small fields require padding. Losing one
        // byte would force an eight-position split, too short for this pass.
        require(!layer_prefill(d, tokens, n, bytes + host - 1, next, report, 1), "short packed budget accepted");
        require(layer_prefill(d, tokens, n, bytes + host, next, report, 1), "exact packed budget refused");
        require(report.span_capacity == n && report.span_bytes == bytes && next == expected,
                "wrong packed layout or prediction at the exact budget");
        // Saving commits pending work. Step directly first so it cannot mask
        // an unfinished fold or an incorrect MTP carry.
        const auto advance = [&] {
            int32_t prediction;
            require(d.step(expected, prediction, report, why), why);
            auto logits = std::vector<uint16_t>(d.logits(), d.logits() + s.vocab);
            return std::make_tuple(prediction, logits, save(d));
        };
        const auto live = advance();
        d.load_state(state.data(), state.size());
        require(advance() == live, "packed continuation changed after restore");
        d.restart();
    }

    const auto &table = d.row_sources().embedding;
    const uint64_t block = engine::RowReader::kBlock;

    const auto ended_at = [&](uint64_t position) {
        return d.position() == position && !d.step(1, chosen[0], report, why) &&
               why.find("failed on an earlier token") != std::string::npos;
    };
    const auto replay = [&] {
        require(d.forward(input, kForwardWidth, chosen, report, why), why);
        require(d.forward(input + kForwardWidth, n - kForwardWidth, chosen, report, why), why);
        require(chosen[n - kForwardWidth - 1] == expected && save(d) == state, "a failed forward changed the next sequence");
        d.restart();
    };

    // Regression: fail each of a forward's first allocations, alone and with all that follow. They
    // cover its two row requests and the start of layer 0. Every failure must end the sequence,
    // and restart must leave no row that still lands: the slow embedding row would show one.
    const uint64_t slow = table.offset + tokens[0] * d.shape().hidden * 2ull;
    for (unsigned i = 0; i < 40; ++i) {
        faults.arm({cache::ReadFaultKind::kStall, table.file_id, slow / block * block, block, 50, 1});
        bool ok = false;
        keep_failing = i % 2;
        allocations_left = i / 2;
        try {
            ok = d.forward(input, kForwardWidth, chosen, report, why);
        } catch (const std::bad_alloc &) {
        }
        allocations_left = -1;
        keep_failing = false;
        require(!ok && ended_at(0), "a step followed a forward that ran out of memory at allocation " + std::to_string(i / 2));
        d.restart();
        faults.disarm();
        const auto ended = d.row_stats().rows;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        require(d.row_stats().rows == ended, "a row landed after the restart");
    }
    replay();

    // Regression: the same for an exception once both row requests have ended. The hook throws while
    // the lease holds the experts of the n-gram layer and no batch reads them.
    const auto throw_before_commit = [&](const int64_t *block_tokens, uint32_t width) {
        const uint64_t position = d.position();
        d.set_commit_hook([&](uint64_t, uint32_t layer, uint32_t, const std::vector<ReadyExpertSlot> &) {
            if (layer == d.shape().ple_layer) throw std::runtime_error("before commit");
        });
        refused([&] { d.forward(block_tokens, width, chosen, report, why); }, "before commit");
        d.set_commit_hook({});
        no_pins();
        require(!stream.cache().stats().quarantined_slots, "an idle lease was quarantined");
        require(ended_at(position), "a step followed a forward whose hook threw");
        refused([&] { d.state_size(); }, "failed");
    };
    throw_before_commit(input, kForwardWidth);
    d.restart();
    replay();
    require(d.forward(input, kForwardWidth, chosen, report, why), why);
    throw_before_commit(input + kForwardWidth, n - kForwardWidth);
    d.load_state(state.data(), state.size());
    require(save(d) == state, "load did not recover a forward whose hook threw");
    d.restart();

    // Fail a read in tile two, after the first GDN fold has completed.
    const uint64_t offset = table.offset + tokens[kForwardWidth] * d.shape().hidden * 2ull;
    faults.arm({cache::ReadFaultKind::kError, table.file_id, offset / block * block, block, 0, 1});
    refused(run, "rows");
    require(faults.fired() == 1 && !d.position() && !d.step(1, chosen[0], report, why), "continued a partial fold");
    faults.disarm();
    d.restart();

    // The same row again, ending only after the pass gave up on it. Its late
    // copy lands in the tile buffer, so restart must wait before the next pass.
    faults.arm({cache::ReadFaultKind::kStall, table.file_id, offset / block * block, block, uint64_t(d.config().row_wait_ms) * 3 / 2, 1});
    refused(run, "rows timed out");
    require(faults.fired() == 1, "missing row stall");
    const auto landed = d.row_stats().rows;
    d.restart();
    require(d.row_stats().rows > landed, "restart did not wait for the late row");
    faults.disarm();

    // Replace the binding under both attempts. The second refusal must fail
    // the pass and release its lease.
    const auto rebind = [&](uint32_t layer, const ReadyExpertSlot &slot) {
        const auto *entry = stream.catalog().entry({0, layer, slot.expert_id});
        require(entry, "unknown routed key");
        const auto &b = entry->blocks[0];
        F11KBinding binding{slot.gate_up.weights_slice.offset_bytes, b.rows, b.k, b.exception_base, b.exception_length};
        ComputeError err;
        if (!device.bind_f11_k_block(const_cast<DeviceBuffer &>(stream.slots()), binding, stream.config().block_check, err))
            throw std::runtime_error(err.format());
    };
    unsigned attempts = 0;
    d.set_commit_hook([&](uint64_t, uint32_t layer, uint32_t, const std::vector<ReadyExpertSlot> &slots) {
        ++attempts;
        rebind(layer, slots.front());
    });
    refused(run, "stage commit");
    require(attempts == 2, "a lost binding was not retried exactly once");
    no_pins();
    d.restart();

    // Invalidate the first binding between encode and commit. A retry must
    // replay the same pairs under the same pin and consume no extra key.
    unsigned injected = 0;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    d.set_commit_hook([&](uint64_t, uint32_t layer, uint32_t attempt, const std::vector<ReadyExpertSlot> &slots) {
        require(slots.size() == 1 && !d.release_routes(why), "lease size or early release");
        const auto &slot = slots.front();
        if (!attempt) require(seen.emplace(layer, slot.expert_id).second, "expert leased twice across tiles");
        if (injected) return;
        rebind(layer, slot);
        ++injected;
    });
    run();
    require(injected == 1 && report.rebuilt_batches == 1, "stale binding was not rebuilt once");
    require(report.hits + report.demand_misses == seen.size(), "lookup count differs from the layer unions");
    require(next == expected && save(d) == state, "single-slot prefill changed output or state");
    if (packed) {
        // At most 13 jobs share each single-slot lease. The refused commit
        // must not add a submission or an activation to the totals.
        const size_t jobs = n * d.shape().top_k * d.shape().qsa.size();
        require(report.span_capacity == control.span_capacity && report.batches == control.batches &&
                report.dispatches + jobs == control.dispatches + seen.size() && jobs > seen.size(),
                "expected one routed SwiGLU per nonempty submission");
        std::cout << "PASS packed span " << report.span_capacity << ", shared bytes " << control.span_bytes << " -> "
                  << report.span_bytes << ", routed SwiGLU " << jobs << " -> " << seen.size() << '\n';
    }
    no_pins();
    d.restart();
    d.set_commit_hook({});

    // Cross both a 64-row reduction boundary and the last partial tile.
    // The final prediction, the MTP carry and the folded state must survive.
    {
        int prompt[65];
        for (unsigned j = 0; j < 65; ++j) prompt[j] = tokens[j % n];
        int32_t choice = -1;
        for (unsigned first = 0; first < 65; first += kForwardWidth) {
            const auto width = std::min(65u - first, kForwardWidth);
            int64_t block[kForwardWidth];
            std::copy_n(prompt + first, width, block);
            require(d.forward(block, width, chosen, report, why), why);
            choice = chosen[width - 1];
        }
        const auto reference = save(d);
        d.restart();
        require(layer_prefill(d, prompt, 65, 64ull << 20, next, report), "long prefill fallback");
        require(report.prefill_spans == 1 && report.span_capacity == 65 && report.span_bytes > 0 &&
                report.span_bytes <= (64ull << 20), "incorrect prefill span accounting");
        require(next == choice && save(d) == reference, "long prefill changed the prediction or saved state");
        if (F11Policy::selected(device).qualified())
            require(report.head_skipped, "bounded prompt still projected every intermediate tile");
        no_pins();
        d.restart();
    }

    // Fail the load of an expert that the pass routes and has since evicted.
    const auto victim = std::find_if(seen.begin(), seen.end(), [&](const auto &key) {
        return stream.cache().find({0, key.first, key.second}) == cache::kNoSlot;
    });
    require(victim != seen.end(), "the fixture's unions fit the cache");
    const auto &source = stream.catalog().entry({0, victim->first, victim->second})->source;
    expert_faults.arm({cache::ReadFaultKind::kError, source.file, source.offset, stream.catalog().slot_bytes(), 0, 1});
    refused(run, "expert load");
    require(expert_faults.fired() == 1, "missing expert read fault");
    expert_faults.disarm();
    no_pins();
    d.restart();

    d.set_commit_hook([](auto, auto, auto, const auto &) { throw std::runtime_error("before commit"); });
    refused(run, "before commit");
    no_pins();
    d.load_state(state.data(), state.size());
    require(save(d) == state, "load did not recover a failed pass");
    d.restart();

    // Arm a read only after the main embeddings have landed. Token 7 is
    // the first true successor the MTP layer needs during the head pass.
    d.set_commit_hook({});
    const uint64_t successor = table.offset + tokens[1] * d.shape().hidden * 2ull;
    d.set_wait_fault([&](uint64_t, uint32_t layer) {
        if (layer == d.shape().qsa.size())
            faults.arm({cache::ReadFaultKind::kError, table.file_id, successor / block * block, block, 0, 1});
        return true;
    });
    refused(run, "MTP embedding");
    require(faults.fired() == 1, "missing MTP fault");
    d.set_wait_fault({});
    faults.disarm();
    d.restart();

    auto *head = static_cast<uint16_t *>(d.tensor("lm_head.weight")->contents());
    const auto old = head[0];
    head[0] = 0x7fc0;
    refused(run, "nonfinite prompt logit");
    head[0] = old;
    refused([&] { d.state_size(); }, "failed");
    no_pins();
    d.restart();

    // Regression: a GPU error in any batch of a forward or of a pass. The batch has ended, so its
    // slots are free again and the sequence can start over.
    for (uint32_t at = 0; at <= d.shape().qsa.size(); ++at) {
        for (bool pass : {false, true}) {
            d.set_device_fault([at](uint64_t, uint32_t layer) { return layer == at; });
            if (pass) refused(run, "GPU reported an error");
            else require(!d.forward(input, kForwardWidth, chosen, report, why) && why.find("GPU reported an error") != std::string::npos,
                         "missing GPU error");
            d.set_device_fault({});
            no_pins();
            require(!stream.cache().stats().quarantined_slots && ended_at(0), "a GPU error kept its slots or its sequence");
            if (pass) d.load_state(state.data(), state.size());
            d.restart();
        }
    }
    run();
    require(next == expected && save(d) == state, "a GPU error changed the next sequence");
    d.restart();

    bool reading = false;
    d.set_commit_hook([&](auto, auto, auto, const auto &) { reading = true; });
    d.set_wait_fault([&](auto, auto) { return !reading; });
    refused(run, "completion was not reported");
    require(stream.cache().stats().quarantined_slots == 1, "lost completion did not quarantine the lease");
    refused([&] { d.restart(); }, "not reported");
    refused([&] { d.load_state(state.data(), state.size()); }, "not reported");
}

enum class Caller { kStep, kPrefill, kCommit, kDraft };

// Regression: a wait that throws leaves it unknown whether the batch still runs, whoever submitted
// it. Each case needs a decoder of its own, which cannot go on afterwards.
void check_lost_wait(Caller caller, Qwen4Decoder &d, const weights::WeightStore &store, ExpertStream &stream) {
    const auto &s = d.shape();
    const int tokens[kForwardWidth + 1] = {1, 7, 3, 11, 12, 1, 20, 14, 9};
    int64_t input[kForwardWidth];
    std::copy_n(tokens, kForwardWidth, input);
    int32_t chosen[kForwardWidth];
    DecodeTokenReport report;
    std::string why;
    int next = -1;
    const auto quarantined = stream.cache().stats().quarantined_slots;
    // The layer the lost batch begins: the one after the leased layer, or 0 for a fold.
    const auto lose = [&](uint32_t lost) {
        d.set_wait_fault([lost](uint64_t, uint32_t layer) {
            if (layer == lost) throw std::runtime_error("lost wait");
            return true;
        });
    };
    const auto stopped = [&] {
        return !d.step(1, chosen[0], report, why) && why.find("failed on an earlier token") != std::string::npos;
    };
    uint32_t leased = 0;
    switch (caller) {
    case Caller::kStep:
        leased = s.top_k;
        lose(s.ple_layer + 1);
        refused([&] { d.step(1, chosen[0], report, why); }, "lost wait");
        break;
    case Caller::kPrefill:
        leased = 1;
        lose(s.ple_layer + 1);
        refused([&] { layer_prefill(d, tokens, kForwardWidth + 1, 4ull << 20, next, report, leased); }, "lost wait");
        break;
    case Caller::kCommit:
        // An exception before the fold is committed ends the sequence too, but it can start over.
        require(d.forward(input, kForwardWidth, chosen, report, why), why);
        allocations_left = 0;
        refused([&] { d.commit(why); }, "bad_alloc");
        require(stopped(), "a step followed a fold that ran out of memory");
        d.restart();
        require(d.forward(input, kForwardWidth, chosen, report, why), why);
        lose(0);
        refused([&] { d.commit(why); }, "lost wait");
        break;
    case Caller::kDraft: {
        auto owned = std::make_unique<MtpDecoder>(d, store, reference::MtpConfig{});
        auto &head = *owned;
        d.attach_mtp(std::move(owned), false);
        require(d.forward(input, kForwardWidth, chosen, report, why) && d.commit(why), why);
        leased = s.top_k;
        lose(static_cast<uint32_t>(s.qsa.size()) + 1);
        refused([&] { head.draft(d.history(), tokens[kForwardWidth], nullptr); }, "lost wait");
        require(head.failed(), "a draft head went on after a lost wait");
        break;
    }
    }
    require(stream.cache().stats().quarantined_slots == quarantined + leased, "a lost wait did not quarantine exactly its lease");
    require(DecoderFaultTest::keeps_prefill_span(d) == (caller == Caller::kPrefill), "wrong owner of the prefill span");
    require(caller == Caller::kDraft || stopped(), "a step followed a lost wait");
    refused([&] { d.restart(); }, "not reported");
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "usage: test_layer_prefill kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT");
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
    DecodeWeights staged;
    if (!stage_decode_fixture(*device, *store, s, staged, err)) throw std::runtime_error(err.format());
    ExpertStreamConfig config;
    config.shape = {static_cast<int32_t>(s.hidden), static_cast<int32_t>(s.inter), s.experts, s.top_k};
    config.sample_store = false;
    {
        std::unique_ptr<ExpertStream> main_only;
        config.capacity = config.pinned_routes * s.top_k;
        config.exceptions = ExceptionPlace::kList;
        require(ExpertStream::open(*device, *store, config, main_only, why), why);
        check_exception_prefix(*store, *main_only, false);
    }
    config.forward_width = kForwardWidth;
    config.capacity = (2 * kForwardWidth + 1) * s.top_k;
    config.include_mtp = true;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(*device, *store, config, stream, why), why);
    check_exception_prefix(*store, *stream, true);
    check_exception_place(*device, *store, config);
    cache::FaultSource faults, expert_faults;
    config.fault_source = &expert_faults;
    config.exceptions = ExceptionPlace::kSlots;
    require(ExpertStream::open(*device, *store, config, stream, why), why);
    std::unique_ptr<Qwen4Decoder> decoder;
    Qwen4DecoderConfig options;
    options.context = 80;
    options.row_fault_source = &faults;
    options.row_wait_ms = 2000;
    require(Qwen4Decoder::open(*device, *store, *stream, std::move(staged), options, decoder, why), why);
    reference::MtpConfig mtp;
    mtp.norm_per_stream = true;
    mtp.now = [clock = 0.0]() mutable { return clock += 1; };
    auto layer = std::make_unique<MtpDecoder>(*decoder, *store, mtp);
    auto &head = *layer;
    decoder->attach_mtp(std::move(layer), mtp.norm_per_stream);
    check_flush_charge(*decoder, head);
    check_failed_draft(*decoder, head, faults);
    check_late_successor(*decoder, faults);
    check(*decoder, *device, *stream, faults, expert_faults);

    for (Caller caller : {Caller::kStep, Caller::kPrefill, Caller::kCommit, Caller::kDraft}) {
        decoder.reset();
        DecodeWeights again;
        if (!stage_decode_fixture(*device, *store, s, again, err)) throw std::runtime_error(err.format());
        require(Qwen4Decoder::open(*device, *store, *stream, std::move(again), options, decoder, why), why);
        check_lost_wait(caller, *decoder, *store, *stream);
    }
    check_retention_budget(s, config.shape, stream->cache().config());
    check_switch_defaults(s, config.shape, stream->cache().config());
    check_reads_budget(s, config.shape);
    std::cout << "PASS layer prefill flush charges, failed drafts, preflight, single-slot unions, binding retries, row and expert faults, recovery and quarantine\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
