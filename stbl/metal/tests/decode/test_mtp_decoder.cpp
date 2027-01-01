// Run against the converted decode --write-fixture checkpoint with a CPU
// dispatcher. Feed the device head the reference main streams so that a
// difference here belongs to the draft layer alone.
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "models/qwen4_moe/metal/reference/host_decode.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;
namespace cache = stbl::metal::cache;
namespace engine = stbl::metal::engine;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static uint64_t resident_bytes(const DecodeWeights &weights) {
        uint64_t bytes = 0;
        for (const auto &entry : weights.resident) bytes += entry.second.bytes();
        return bytes;
    }

    static uint64_t allocated(const Qwen4Decoder &d) {
        return resident_bytes(d.weights_) + d.residents_.bytes() + d.work_.bytes() + d.state_.bytes() + d.logits_.bytes();
    }

    static uint64_t allocated(const MtpDecoder &d) {
        return allocated(d.layer_) + d.carry_.size() * sizeof(uint16_t) + (d.draft_ ? d.draft_->bytes() : 0);
    }

    static bool has_workspace(const MtpDecoder &d) { return d.layer_.layout_.qsa_workspace; }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

struct MainOutput : reference::StageSink {
    int last = 0;
    std::vector<uint16_t> words;
    void stage(int64_t, int layer, const char *name, reference::StageType, const void *data, size_t count) override {
        if (last != layer || std::strcmp(name, "stream")) return;
        const auto *p = static_cast<const uint16_t *>(data);
        words.insert(words.end(), p, p + count);
    }
};

// With 4-bit draft weights the drafts may differ from the reference, so these count how many agree.
bool draft_q4 = false;
int compared = 0, agreed = 0;

void match_reference(const std::vector<reference::DraftPrediction> &actual, const std::vector<reference::DraftPrediction> &expected);

void match(const std::vector<reference::DraftPrediction> &actual, const std::vector<reference::DraftPrediction> &expected) {
    require(actual.size() == expected.size(), "wrong draft count");
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto &a = actual[i], &b = expected[i];
        require(a.token == b.token && a.alternate == b.alternate && a.margin == b.margin,
                "draft mismatch at depth " + std::to_string(i));
    }
}

void match_reference(const std::vector<reference::DraftPrediction> &actual, const std::vector<reference::DraftPrediction> &expected) {
    if (!draft_q4) return match(actual, expected);
    require(actual.size() == expected.size(), "wrong draft count");
    // After the first other token the two drafts go on from different texts.
    for (size_t i = 0; i < actual.size(); ++i) {
        ++compared, agreed += actual[i].token == expected[i].token;
        if (actual[i].token != expected[i].token) break;
    }
}

// Lookups of a draft in the expert cache.
uint64_t routed(const ModelShape &s) { return draft_q4 ? 0 : s.top_k; }

std::vector<uint8_t> save(MtpDecoder &head, const std::vector<int64_t> &history) {
    engine::SessionState file(1, 1);
    head.session(file, history.size());
    std::vector<uint8_t> bytes(file.bytes(history.size()));
    file.save(history, bytes.data(), bytes.size());
    return bytes;
}

void check_head(Qwen4Decoder &main, const weights::WeightStore &store, reference::WeightSource &weights, bool per_stream) {
    const auto &s = main.shape();
    std::string why;
    reference::MtpConfig cfg;
    cfg.norm_per_stream = per_stream;
    cfg.now = [] { return 1.0; };
    reference::HostDecoder host;
    require(host.open(s, weights, 4, why, {}, &cfg), why);
    MtpDecoder head(main, store, cfg);
    MainOutput sink;
    sink.last = static_cast<int>(s.qsa.size()) - 1;
    std::vector<int64_t> history;
    const auto feed = [&](const std::vector<int64_t> &tokens) {
        sink.words.clear();
        std::vector<reference::StepResult> results;
        require(host.forward(tokens.data(), tokens.size(), results, &sink, why), why);
        require(sink.words.size() == tokens.size() * s.streams * s.hidden, "missing main streams");
        history.insert(history.end(), tokens.begin(), tokens.end());
        head.flush(history, sink.words.data(), tokens.size());
    };
    const auto fixed = [&](int token) {
        std::vector<reference::DraftPrediction> expected;
        require(host.draft(token, cfg.drafts, expected, why), why);
        const auto before = save(head, history);
        const auto lookups = head.hits() + head.misses();
        const auto actual = head.draft(history, token, nullptr);
        match_reference(actual, expected);
        require(save(head, history) == before, "speculative row entered saved state");
        require(head.hits() + head.misses() - lookups == cfg.drafts * routed(s), "missing group 1 acquisitions");
        return actual;
    };

    feed({1, 2, 3, 4, 5, 6, 7, 8});
    fixed(9);
    // The anchor at position 11 closes a pool and starts index selection.
    // Flush a different successor after restoring the incomplete group.
    feed({10, 11, 12, 13});
    const auto checkpoint = save(head, history);
    const auto expected = fixed(14);
    head.restart();
    head.validate_session(checkpoint.data(), checkpoint.size());
    engine::SessionState file(1, 1);
    head.session(file, history.size());
    file.load(checkpoint.data(), checkpoint.size(), history.size(), s.vocab, history);
    head.loaded(history.size());
    match(head.draft(history, 14, nullptr), expected);
    feed({15});
    fixed(16);
    if (s.vocab == 4096 && !per_stream) {
        // Force the anchor's mask to extend into a second 128-key block.
        while (history.size() < 127) feed(std::vector<int64_t>(std::min<size_t>(8, 127 - history.size()), 18));
        require(reference::draft_rows(s, history) == 1024, "expected a restricted head");
        fixed(19);
        feed({2050});
        require(reference::draft_rows(s, history) == 3072, "draft prefix did not expand");
        fixed(20);
    }

    if (draft_q4) return;  // the margins of other drafts give the rule another state
    const engine::VerifyPrice price{1.0, 0.001, 0.0};
    std::vector<reference::DraftPrediction> automatic;
    require(host.draft(17, cfg.drafts, automatic, why, &price), why);
    require(!automatic.empty(), "test price never verifies a draft");
    if (s.vocab == 4096) require(automatic.front().margin > 0, "fixture needs a positive calibration gap");
    match(head.draft(history, 17, &price), automatic);
    std::vector<int64_t> verify{17};
    for (auto p : automatic) verify.push_back(p.token);
    std::vector<reference::StepResult> outputs;
    require(host.forward(verify.data(), verify.size(), outputs, nullptr, why) && host.rollback(1, why), why);
    head.verdict(1);
    auto image = save(head, history);
    const auto state = host.rule_state();
    auto *rule = image.data() + image.size() - sizeof(uint32_t) - sizeof state;
    require(!std::memcmp(rule, state.data(), sizeof state), "automatic draft fit mismatch");
    const double invalid = -1;
    std::memcpy(rule, &invalid, sizeof invalid);
    bool rejected = false;
    try { head.validate_session(image.data(), image.size()); }
    catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "invalid draft state accepted");
}

// A retry of the rule is one draft, the same as the host reference's, and the rule's words agree
// after every round. A new and a loaded sequence start a new streak.
void check_retry(Qwen4Decoder &main, const weights::WeightStore &store, reference::WeightSource &weights) {
    const auto &s = main.shape();
    std::string why;
    reference::MtpConfig cfg;
    cfg.now = [] { return 1.0; };
    cfg.rule.intercept = -4;
    cfg.rule.slope = 0;
    cfg.rule.calibrate = false;
    cfg.rule.retry = true;
    // Never worth a draft at a chance of 2%. Two rounds pay for a retry: 50 * 31 / 1000.
    const engine::VerifyPrice price{969, 31, 0};
    reference::HostDecoder host;
    require(host.open(s, weights, 4, why, {}, &cfg), why);
    MtpDecoder head(main, store, cfg);
    MainOutput sink;
    sink.last = static_cast<int>(s.qsa.size()) - 1;
    std::vector<int64_t> history;
    const auto restart = [&] {
        host.restart();
        head.restart();
        history = {1, 2};
        sink.words.clear();
        std::vector<reference::StepResult> results;
        require(host.forward(history.data(), history.size(), results, &sink, why), why);
        head.flush(history, sink.words.data(), 2);
    };
    // One round that keeps its anchor alone. Returns the drafts offered, of which `matched` were right.
    const auto round = [&](size_t matched) {
        const int64_t token = 3 + history.size() % 5;
        std::vector<reference::DraftPrediction> expected;
        require(host.draft(token, cfg.drafts, expected, why, &price), why);
        const auto lookups = head.hits() + head.misses();
        const auto actual = head.draft(history, token, &price);
        match(actual, expected);
        require(head.hits() + head.misses() - lookups == actual.size() * s.top_k, "a retry projected more than it offered");
        std::vector<int64_t> block{token};
        for (const auto &p : actual) block.push_back(p.token);
        matched = std::min(matched, actual.size());
        sink.words.clear();
        std::vector<reference::StepResult> results;
        require(host.forward(block.data(), block.size(), results, &sink, why) && host.rollback(1, why, matched), why);
        head.verdict(1, matched);
        history.push_back(token);
        head.flush(history, sink.words.data(), 1);
        const auto image = save(head, history);
        const auto words = host.rule_state();
        require(!std::memcmp(image.data() + image.size() - sizeof(uint32_t) - sizeof words, words.data(), sizeof words),
                "retry rule state mismatch");
        return actual.size();
    };
    const auto wait = [&](size_t matched) {
        for (int n = 0; n < 6; ++n) if (const size_t drafts = round(matched)) return drafts == 1 ? n : -1;
        return -1;
    };
    restart();
    require(wait(0) == 2 && wait(0) == 4, "wrong waits between failed retries");
    restart();
    require(wait(1) == 2 && round(1) == 1, "a retry that paid did not earn the next one");
    const auto image = save(head, history);
    engine::SessionState file(1, 1);
    head.session(file, history.size());
    file.load(image.data(), image.size(), history.size(), s.vocab, history);
    head.loaded(history.size());
    host.load_state(1, host.save_state(1));
    require(wait(0) == 2, "a loaded session kept the streak");
}

// A block of committed positions must leave the cache rows, the indexer's
// ring and pools and the carry of one flush per position, byte for byte.
void check_blocks(Qwen4Decoder &main, const weights::WeightStore &store, bool per_stream) {
    const auto &s = main.shape();
    const size_t all = size_t{s.streams} * s.hidden, context = main.config().context;
    std::vector<int64_t> tokens(context);
    std::vector<uint16_t> streams(context * all);
    uint32_t seed = 1;
    const auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    for (auto &t : tokens) t = (next() >> 16) % 64;
    // Finite BF16 words of either sign between 1/8 and 2.
    for (auto &w : streams) w = static_cast<uint16_t>((next() >> 16 & 0x81ffu) + 0x3e00u);
    reference::MtpConfig cfg;
    cfg.norm_per_stream = per_stream;
    MtpDecoder serial(main, store, cfg), block(main, store, cfg);
    std::vector<int64_t> hints;
    cfg.hint = [&](int64_t pos, const std::vector<uint32_t> &) { hints.push_back(pos); };
    MtpDecoder hinted(main, store, cfg);
    const auto prefix = [&](size_t n) { return std::vector<int64_t>(tokens.begin(), tokens.begin() + n); };
    const auto feed = [&](MtpDecoder &head, size_t from, size_t count) {
        head.flush(prefix(from + count), streams.data() + from * all, static_cast<uint32_t>(count));
    };
    // The state after each prefix, one position at a time.
    std::vector<std::vector<uint8_t>> expected(context + 1);
    for (size_t p = 0; p < context; ++p) {
        feed(serial, p, 1);
        expected[p + 1] = save(serial, prefix(p + 1));
    }
    // Every width at every offset within a group of four, and from an empty cache.
    for (uint32_t width = 2; width <= kForwardWidth; ++width) {
        for (size_t lead = 0; lead < 5 && lead + width <= context; ++lead) {
            const size_t end = lead + width;
            const std::string where = " of " + std::to_string(width) + " after " + std::to_string(lead);
            for (auto *head : {&block, &hinted}) {
                head->restart();
                if (lead) feed(*head, 0, lead);
                hints.clear();
                feed(*head, lead, width);
                require(save(*head, prefix(end)) == expected[end], "state differs for a block" + where);
            }
            require(!hints.empty() && hints.back() == int64_t(end) - 2, "missing newest hint for a block" + where);
            require(hints.size() == 1 || width == 2 || (!lead && width == 3), "extra hints for a block" + where);
        }
    }
    // Cross the index budget and, on the wide fixture, a 128-key block. The
    // drafts before each block write past its start and must not leak into it.
    block.restart();
    for (size_t p = 0; p < context; p += kForwardWidth) {
        const size_t end = std::min<size_t>(context, p + kForwardWidth);
        feed(block, p, end - p);
        require(save(block, prefix(end)) == expected[end], "state differs for a block at " + std::to_string(p));
        if (end == context || p % 32 == 0) block.draft(prefix(end), 7, nullptr);
    }
    match(block.draft(tokens, 7, nullptr), serial.draft(tokens, 7, nullptr));
}

// The drafts after each position of a sequence, and the state they leave.
struct Drafted {
    std::vector<std::vector<reference::DraftPrediction>> drafts;
    std::vector<std::vector<uint8_t>> states;
};

Drafted draft_sequence(MtpDecoder &head, const ModelShape &s, size_t context) {
    Drafted r;
    std::vector<int64_t> history;
    std::vector<uint16_t> streams(size_t{s.streams} * s.hidden);
    uint32_t seed = 5;
    const auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    while (history.size() < context) {
        for (auto &w : streams) w = static_cast<uint16_t>((next() >> 16 & 0x81ffu) + 0x3e00u);
        history.push_back((next() >> 16) % 64);
        head.flush(history, streams.data(), 1);
        r.drafts.push_back(head.draft(history, 7, nullptr));
        r.states.push_back(save(head, history));
    }
    return r;
}

// The compact kernels must draft the same as the serial one, for anchors and extensions.
// The compact library stays loaded, so the checks after this one run with it.
void check_attention_kernels(Qwen4Decoder &main, const weights::WeightStore &store, Dispatcher &d, const std::string &compact) {
    const auto &s = main.shape();
    const size_t context = main.config().context;
    const auto compare = [&](const Drafted &got, const Drafted &want, const char *what) {
        for (size_t i = 0; i < want.drafts.size(); ++i) {
            try { match(got.drafts[i], want.drafts[i]); }
            catch (const std::runtime_error &e) {
                throw std::runtime_error(std::string(what) + ", anchor at position " + std::to_string(i) + ": " + e.what());
            }
        }
        require(got.states == want.states, std::string("another state of the draft layer with ") + what);
        std::cout << "PASS the draft layer with " << what << ", " << context << " positions\n";
    };
    MtpDecoder serial(main, store, {});
    require(!DecoderFaultTest::has_workspace(serial), "the draft layer has a workspace without the compact kernels");
    const Drafted expected = draft_sequence(serial, s, context);
    ComputeError err;
    require(d.load_library(kCompactLibrary, compact, err), err.format());
    MtpDecoder small(main, store, {});
    require(DecoderFaultTest::has_workspace(small), "the draft layer does not use the compact kernels");
    compare(draft_sequence(small, s, context), expected, "compact attention");
}

void check_timing(Qwen4Decoder &main, const weights::WeightStore &store) {
    const auto &s = main.shape();
    double clock = 0;
    unsigned hints = 0;
    reference::MtpConfig cfg;
    cfg.drafts = 2;
    cfg.rule.margin = false;
    cfg.rule.dynamic = 2;
    cfg.now = [&] { return clock++; };
    cfg.hint = [&](int64_t pos, const std::vector<uint32_t> &ids) {
        require(!pos && ids.size() == s.top_k, "bad successor hint");
        ++hints;
    };
    MtpDecoder head(main, store, cfg);
    std::vector<int64_t> history{1, 2};
    std::vector<uint16_t> streams(history.size() * s.streams * s.hidden);
    const auto lookups = head.hits() + head.misses();
    head.flush(history, streams.data(), history.size());
    require(hints == 1 && lookups == head.hits() + head.misses(), "flush acquired experts");

    // One second per measured interval. Include the flush in round time,
    // then observe the first and later heads individually without margins.
    const engine::VerifyPrice price{1, 0.001, 0};
    auto predictions = head.draft(history, 3, &price);
    require(predictions.size() == cfg.drafts, "blind draft count");
    head.verdict(2);
    engine::DraftRule expected(cfg.rule);
    auto round = expected.start(price, 1);
    std::vector<float> margins;
    for (unsigned i = 0; i < cfg.drafts; ++i) {
        require(expected.worth(round, 0, 0), "bad blind test price");
        expected.observe(i, 1);
        margins.push_back(predictions[i].margin);
    }
    expected.finish(margins, 2, 6);
    const auto bytes = save(head, history);
    const auto words = expected.save();
    require(!std::memcmp(bytes.data() + bytes.size() - sizeof(uint32_t) - sizeof words, words.data(), sizeof words),
            "timing or rate update mismatch");
    const engine::VerifyPrice expensive{0, 100, 0};
    require(head.draft(history, 4, &expensive).empty(), "blind rule did not stop before the first projection");
    require(head.hits() + head.misses() - lookups == cfg.drafts * routed(s), "unexpected expert reads");
}

std::vector<uint8_t> save(Qwen4Decoder &d) {
    std::vector<uint8_t> image(d.state_size());
    require(d.save_state(image.data(), image.size()) == image.size(), "short save");
    return image;
}

// The rule words end the image, before its CRC. Their first is the moving average of the flushes.
double flush_average(const std::vector<uint8_t> &image) {
    double value;
    std::memcpy(&value, image.data() + image.size() - sizeof(uint32_t) - sizeof(engine::DraftRule::Saved), sizeof value);
    return value;
}

void step(Qwen4Decoder &d, int64_t token) {
    int32_t next;
    DecodeTokenReport report;
    std::string why;
    require(d.step(token, next, report, why), why);
}

// A draft pays for the flush its own commit runs, once, and for no other.
void check_flush_charge(Qwen4Decoder &main, const weights::WeightStore &store) {
    constexpr double kFlush = 0.125;  // exact in binary, so the averages compare exactly
    double clock = 0;
    reference::MtpConfig cfg;
    cfg.rule.step_seconds = 0.001;
    cfg.now = [&] { return clock; };
    // Only a flush reports a successor, so no other work takes time.
    cfg.hint = [&](int64_t, const std::vector<uint32_t> &) { clock += kFlush; };
    auto layer = std::make_unique<MtpDecoder>(main, store, cfg);
    auto &head = *layer;
    main.restart();
    main.attach_mtp(std::move(layer), cfg.norm_per_stream);
    // One more position costs as much as a draft step. Only a slow flush makes a proposal worthwhile.
    const engine::VerifyPrice price{0, 0.001, 0};
    const auto commit = [&] {
        std::string why;
        require(main.commit(why), why);
    };
    const auto draft = [&] {
        commit();
        return head.draft(main.history(), 5, &price).size();
    };

    step(main, 1);
    step(main, 2);
    const auto session = save(main);
    require(clock == kFlush, "the save did not flush the last position");
    const auto width = draft();
    const auto continued = save(main);
    main.load_state(session.data(), session.size());
    require(!draft() && !width, "a draft after a save was charged for the save's flush");
    require(save(main) == continued, "a reloaded session drafts differently from the one that was saved");

    step(main, 3);
    commit();
    main.state_size();
    require(draft(), "a state size query dropped the flush of a draft");
    require(flush_average(save(main)) == 0.1 * kFlush, "a draft was not charged for its own flush");
    step(main, 4);
    draft();
    draft();
    require(flush_average(save(main)) == 0.9 * (0.9 * (0.1 * kFlush) + 0.1 * kFlush), "two drafts were charged for one flush");
    main.attach_mtp(nullptr, false);  // the clock ends here
}

// The first block of the token's row, where the reader begins.
void fail_embedding(cache::FaultSource &faults, const Qwen4Decoder &main, int token) {
    const auto &table = main.row_sources().embedding;
    const uint64_t block = engine::RowReader::kBlock, row = table.offset + uint64_t(token) * main.shape().hidden * 2;
    faults.arm({cache::ReadFaultKind::kError, table.file_id, row / block * block, block, 0, 1});
}

void check_failed_row(Qwen4Decoder &main, const weights::WeightStore &store, cache::FaultSource &faults) {
    const auto &s = main.shape();
    MtpDecoder head(main, store, {});
    std::vector<uint16_t> streams(s.streams * s.hidden);
    head.flush({1}, streams.data(), 1);
    const auto expected = head.draft({1}, 2, nullptr);
    fail_embedding(faults, main, 2);
    bool failed = false;
    try { head.draft({1}, 2, nullptr); }
    catch (const std::runtime_error &e) { failed = std::string(e.what()).find("MTP embedding") != std::string::npos; }
    faults.disarm();
    require(failed && head.failed(), "a failed embedding read did not end the draft");
    head.restart();
    head.flush({1}, streams.data(), 1);
    match(head.draft({1}, 2, nullptr), expected);

    // The same row as the second of a block, and a clean single row after it.
    std::vector<uint16_t> more(4 * streams.size());
    head.restart();
    head.flush({1}, streams.data(), 1);
    fail_embedding(faults, main, 2);
    failed = false;
    try { head.flush({1, 40, 2, 41, 42}, more.data(), 4); }
    catch (const std::runtime_error &e) { failed = std::string(e.what()).find("MTP embedding") != std::string::npos; }
    faults.disarm();
    require(failed && head.failed(), "a failed embedding read did not end the block");
    head.restart();
    head.flush({1}, streams.data(), 1);
    match(head.draft({1}, 2, nullptr), expected);
}

void check_completion(Qwen4Decoder &main, const weights::WeightStore &store, ExpertStream &stream) {
    const auto &s = main.shape();
    MtpDecoder head(main, store, {});
    std::vector<uint16_t> streams(s.streams * s.hidden);
    head.flush({1}, streams.data(), 1);
    main.set_wait_fault([&](uint64_t, uint32_t layer) { return layer != s.qsa.size() + 1; });
    bool failed = false;
    try { head.draft({1}, 2, nullptr); }
    catch (const std::runtime_error &e) { failed = std::string(e.what()).find("completion was not reported") != std::string::npos; }
    require(failed && stream.cache().stats().quarantined_slots == routed(s), "lost MTP completion did not quarantine slots");
    failed = false;
    try { head.restart(); }
    catch (const std::runtime_error &e) { failed = std::string(e.what()).find("not reported") != std::string::npos; }
    require(failed && head.failed(), "MTP restarted under a submission that may still run");
    main.set_wait_fault({});
}

// A draft fails after its commit, when the main decoder has nothing left to
// flush. The next forward must not extend the main state without its MTP rows.
void check_attached_failure(Qwen4Decoder &main, const weights::WeightStore &store, cache::FaultSource &faults) {
    auto layer = std::make_unique<MtpDecoder>(main, store, reference::MtpConfig{});
    auto &head = *layer;
    main.restart();
    main.attach_mtp(std::move(layer), false);
    const auto refused = [](auto call, const std::string &reason) {
        try { call(); }
        catch (const std::exception &e) { return std::string(e.what()).find(reason) != std::string::npos; }
        return false;
    };
    const auto stopped = [&] {
        int32_t next;
        DecodeTokenReport report;
        std::string why;
        // The second call would also be refused by a main decoder that had failed late.
        for (int i = 0; i < 2; ++i)
            if (main.step(3, next, report, why) || why.find("MTP failed") == std::string::npos) return false;
        return !main.commit(why) && main.position() == 1 && main.history() == std::vector<int64_t>{1};
    };
    const auto draft = [&] { head.draft(main.history(), 2, nullptr); };

    step(main, 1);
    const auto session = save(main);
    step(main, 3);
    const auto expected = save(main);
    for (bool reload : {true, false}) {
        main.load_state(session.data(), session.size());
        fail_embedding(faults, main, 2);
        require(refused(draft, "MTP embedding") && head.failed(), "missing draft fault");
        faults.disarm();
        require(stopped(), "the main decoder went on after its MTP layer failed");
        if (reload) {
            main.load_state(session.data(), session.size());
        } else {
            main.restart();
            step(main, 1);
        }
        step(main, 3);
        require(save(main) == expected, "a failed draft changed the sequence after recovery");
    }

    // A GPU error ends the batch that reports it, so both decoders can start over.
    for (bool reload : {true, false}) {
        main.load_state(session.data(), session.size());
        main.set_device_fault([&](uint64_t, uint32_t layer) { return layer == main.shape().qsa.size() + 1; });
        require(refused(draft, "GPU reported an error") && head.failed(), "missing GPU error");
        main.set_device_fault({});
        require(stopped(), "the main decoder went on after a GPU error in its MTP layer");
        if (reload) {
            main.load_state(session.data(), session.size());
        } else {
            main.restart();
            step(main, 1);
        }
        step(main, 3);
        require(save(main) == expected, "a GPU error in a draft changed the sequence after recovery");
    }

    main.load_state(session.data(), session.size());
    main.set_wait_fault([&](uint64_t, uint32_t layer) { return layer != main.shape().qsa.size() + 1; });
    require(refused(draft, "completion was not reported"), "missing completion fault");
    require(stopped(), "the main decoder went on after its MTP layer lost a completion");
    require(refused([&] { main.load_state(session.data(), session.size()); }, "not reported") &&
            refused([&] { main.restart(); }, "not reported"), "a lost MTP completion did not require a new decoder");
}

}  // namespace

int main(int argc, char **argv) try {
    draft_q4 = argc == 6 && !std::strcmp(argv[5], "--draft-q4");
    require(argc == 5 || draft_q4, "usage: test_mtp_decoder kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT [--draft-q4]");
    std::string dir = argv[4], why;
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    if (!Dispatcher::create(argv[1], "", d, err) || !load_decode_libraries(*d, argv[2], argv[3], err) ||
        !load_forward_libraries(*d, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    const std::string models = argv[3];
    if (draft_q4 && !d->load_library(kDraftLibrary, models.substr(0, models.find_last_of('/') + 1) + "kernels_qwen4_draft.metal", err))
        throw std::runtime_error(err.format());
    std::unique_ptr<weights::WeightStore> store;
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    ModelShape s;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, s, err)) throw std::runtime_error(err.format());
    s.ngram_rows = 64;
    DecodeWeights staged;
    if (!stage_decode_fixture(*d, *store, s, staged, err)) throw std::runtime_error(err.format());
    ExpertStreamConfig config;
    config.shape = {static_cast<int32_t>(s.hidden), static_cast<int32_t>(s.inter), s.experts, s.top_k};
    config.forward_width = kForwardWidth;
    config.capacity = 2 * std::min(s.experts, kForwardWidth * s.top_k) + s.top_k;
    config.include_mtp = !draft_q4;
    config.sample_store = false;
    std::unique_ptr<ExpertStream> stream;
    require(ExpertStream::open(*d, *store, config, stream, why), why);
    std::unique_ptr<Qwen4Decoder> main;
    Qwen4DecoderConfig options;
    options.context = s.vocab == 4096 ? 136 : 13;
    options.draft_q4 = draft_q4;
    cache::FaultSource faults;
    options.row_fault_source = &faults;
    const uint64_t staged_bytes = DecoderFaultTest::resident_bytes(staged);
    require(Qwen4Decoder::open(*d, *store, *stream, std::move(staged), options, main, why), why);

    // The budget starts after staging. Compare the net increase, including the padding
    // added when the decoder replaces the separate MoE tensors with packed residents.
    for (uint32_t drafts : {0u, 1u, 7u}) {
        uint64_t budget = 0;
        require(decoder_budget_bytes(*d, s, options, config.forward_width, drafts, budget, why), why);
        uint64_t actual = DecoderFaultTest::allocated(*main) - staged_bytes;
        if (drafts) {
            reference::MtpConfig cfg;
            cfg.drafts = drafts;
            MtpDecoder head(*main, *store, cfg);
            actual += DecoderFaultTest::allocated(head);
        }
        require(budget == actual, "decoder budget with " + std::to_string(drafts) + " drafts: expected " +
                                  std::to_string(actual) + " bytes, got " + std::to_string(budget));
    }

    auto source = reference::open_checkpoint(dir, why);
    require(bool(source), why);
    for (bool per_stream : {false, true}) check_head(*main, *store, *source, per_stream);
    if (!draft_q4) check_retry(*main, *store, *source);
    for (bool per_stream : {false, true}) check_blocks(*main, *store, per_stream);
    check_timing(*main, *store);
    check_flush_charge(*main, *store);
    check_failed_row(*main, *store, faults);
    const std::string qwen4 = argv[3];
    check_attention_kernels(*main, *store, *d, qwen4.substr(0, qwen4.find_last_of('/') + 1) + "kernels_qwen4_compact.metal");
    check_completion(*main, *store, *stream);
    check_attached_failure(*main, *store, faults);
    std::cout << "PASS MTP draft parity, retries, block flushes, speculative isolation, restore, timing, fit, failure and quarantine\n";
    if (draft_q4) std::cout << "4-bit drafts: " << agreed << " of " << compared << " tokens as with the exact weights\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
