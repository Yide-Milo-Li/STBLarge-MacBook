// Guesses in decode must not show in the output. Against a converted decode --write-fixture checkpoint, a decode with
// drafts gives the predictions, logits and sessions of one without guesses, with the gate and without, with few slots and
// many. A read ahead that fails or hangs and a GPU error cost at most the forward, and leave nothing pinned or held.
#include <algorithm>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>

#include "models/qwen4_moe/metal/mtp_decoder.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace {

using Image = std::vector<uint8_t>;
constexpr int64_t kPrompt[] = {1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 4, 30, 6};
constexpr uint32_t kRounds = 12, kDrafts = 3;

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

struct Device {
    std::unique_ptr<Dispatcher> dispatcher;
    std::unique_ptr<weights::WeightStore> store;
    ModelShape shape;
};

struct Options {
    bool guess = true, gate = false;
    bool q4 = true;       // drafts with their own weights, or through the cache
    uint32_t beyond = 0;  // slots above the smallest number that opens
    int64_t slot_wait = 20000;

    std::string name() const {
        return std::string(!guess ? "no guesses" : gate ? "gated guesses" : "guesses") + (q4 ? ", 4-bit drafts, " : ", cached drafts, ") + std::to_string(beyond) + " slots more";
    }
};

struct Rig {
    const ModelShape &s;
    const Options o;
    cache::FaultSource faults;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> d;
    MtpDecoder *head = nullptr;
    DecodeTokenReport report;
    std::string why;
    int32_t next[kForwardWidth];

    Rig(Device &device, Options options) : s(device.shape), o(options) {
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.include_mtp = !o.q4;
        cfg.prefetch_round = 6;  // also without guesses, so that the slots are the same
        cfg.prefetch_after_prompt = true;
        cfg.guess_readers = o.gate ? 4 : 0;
        cfg.capacity = 2 * std::min(s.experts, s.top_k * kForwardWidth) + (o.q4 ? 0 : s.top_k) + cfg.prefetch_round + o.beyond;
        cfg.sample_store = false;
        cfg.fault_source = &faults;
        require(ExpertStream::open(*device.dispatcher, *device.store, cfg, stream, why), why);
        require(cfg.capacity == stream->cache().config().minimum_slots() + o.beyond, "another smallest cache than expected");
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(*device.dispatcher, *device.store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig c;
        c.context = 192;
        c.slot_wait_ms = o.slot_wait;
        c.early_jobs = 1;
        c.draft_q4 = o.q4;
        c.decode_guesses = o.guess ? 6 : 0;
        if (o.gate) c.guess_least = 0.1;
        require(Qwen4Decoder::open(*device.dispatcher, *device.store, *stream, std::move(staged), c, d, why), why);
        reference::MtpConfig mtp;
        mtp.drafts = kDrafts;
        auto owned = std::make_unique<MtpDecoder>(*d, *device.store, mtp);
        head = owned.get();
        d->attach_mtp(std::move(owned), false);
    }

    void load(const Image &session) { d->load_state(session.data(), session.size()); }
    Image save() {
        Image image(d->state_size());
        require(d->save_state(image.data(), image.size()) == image.size(), "short save");
        return image;
    }
    std::vector<int64_t> draft(int64_t token) {
        require(d->commit(why), why);
        std::vector<int64_t> tokens = {token};
        for (const auto &p : head->draft(d->history(), static_cast<int>(token), nullptr)) tokens.push_back(p.token);
        return tokens;
    }
    Image logits(size_t count) const {
        const auto *p = reinterpret_cast<const uint8_t *>(d->logits());
        return {p, p + count * s.vocab * 2};
    }
    void arm(uint32_t layer, uint32_t expert, cache::ReadFaultKind kind, uint64_t arg = 0) {
        const auto &src = stream->catalog().entry({0, layer, expert})->source;
        faults.arm({kind, src.file, src.offset, stream->catalog().slot_bytes(), arg, 1});
    }
    // Nothing may use a slot or wait for one.
    void idle(const std::string &where, uint32_t quarantined = 0) {
        auto &c = stream->cache();
        c.drain();
        require(c.stats().quarantined_slots == quarantined, where + ": wrong quarantine count");
        for (uint32_t i = 0; i < c.config().capacity; ++i) {
            const auto info = c.slot(i);
            require(!info.pins && !info.waiters && !info.holds, where + ": leaked pin, waiter or hold");
        }
    }
};

// All that a caller can see of a decode.
struct Log {
    std::vector<std::vector<int32_t>> next;
    std::vector<Image> logits, sessions;
    std::vector<std::vector<int64_t>> tokens;

    void check(const Log &want, const std::string &where) const {
        require(tokens == want.tokens, where + ": other drafts");
        require(next == want.next, where + ": another prediction");
        require(logits == want.logits, where + ": other logits");
        require(sessions == want.sessions, where + ": another session");
    }
};

// Rounds of a draft, a forward and a rollback, and now and then what a caller may do in between. With guesses one read of
// each round is slow, so that some are late or still under way when their layer does not want them.
Log play(Rig &r, uint32_t rounds = kRounds) {
    Log log;
    int64_t token = kPrompt[std::size(kPrompt) - 1];
    Qwen4Decoder::PromptPrefix prompt(*r.d);
    require(prompt.forward(kPrompt, 8, r.report, r.why) && prompt.forward(kPrompt + 8, std::size(kPrompt) - 9, r.report, r.why), r.why);
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t i = 0; r.o.guess && i < r.s.experts; ++i) {
            const uint32_t layer = 1 + round % (static_cast<uint32_t>(r.s.qsa.size()) - 1), expert = (round * 11 + i) % r.s.experts;
            if (r.stream->cache().find({0, layer, expert}) != cache::kNoSlot) continue;
            r.arm(layer, expert, cache::ReadFaultKind::kStall, 400);
            break;
        }
        std::vector<int64_t> tokens = r.draft(token);
        log.tokens.push_back(tokens);
        uint32_t count = static_cast<uint32_t>(tokens.size());
        bool single = false;
        switch (round % 9) {
        case 2:  // the caller takes none of the drafts
            single = true, count = 1;
            break;
        case 3:  // or some, and then others
            tokens[2] = (tokens[2] + 1) % r.s.vocab;
            break;
        case 4:  // or more
            tokens.insert(tokens.end(), {9, 25, 4, 30}), count = 8;
            break;
        case 5: {  // a session is saved and loaded between the drafts and the forward
            const Image image = r.save();
            log.sessions.push_back(image);
            r.load(image);
            break;
        }
        case 6: {  // a new sequence starts, and the old one comes back
            const Image image = r.save();
            r.d->restart();
            r.idle("after a restart");
            r.load(image);
            break;
        }
        case 7: {  // a prompt comes instead
            r.idle("before a prompt");
            require(prompt.forward(kPrompt, 8, r.report, r.why), r.why);
            break;
        }
        case 8:  // two drafts in a row
            r.draft(token);
            break;
        }
        require(single ? r.d->step(tokens[0], r.next[0], r.report, r.why) : r.d->forward(tokens.data(), count, r.next, r.report, r.why), r.why);
        log.next.emplace_back(r.next, r.next + count);
        log.logits.push_back(r.logits(count));
        const uint32_t keep = single ? 1 : 1 + round * 5 % count;
        if (!single) require(r.d->rollback(keep, r.why), r.why);
        token = r.next[keep - 1];
    }
    log.sessions.push_back(r.save());
    r.faults.disarm();
    return log;
}

void check_output(Device &device, bool q4, uint32_t beyond) {
    Options o;
    o.q4 = q4, o.beyond = beyond, o.guess = false;
    Log want;
    {
        Rig r(device, o);
        want = play(r);
        require(!r.stream->cache().stats().prefetch_reads, "a guess without the option");
    }
    o.guess = true;
    for (const bool gate : {false, true}) {
        o.gate = gate;
        Rig r(device, o);
        play(r).check(want, o.name());
        const auto st = r.stream->cache().stats();
        require(st.failed_loads == 0 && st.prefetch_reads > 0, o.name() + ": no guess");
        r.idle(o.name());
        std::cout << "PASS " << o.name() << ": " << st.prefetch_reads << " guesses, " << st.prefetch_hits << " right, late "
                  << st.late_prefetch_hits << ", given up " << st.cancelled_reads << "\n";
    }
}

// A forward whose guesses go wrong. part: a kind of read fault, or devices for the faults of the GPU.
void check_failures(Device &device, bool gate, const std::string &part) {
    Options o;
    o.gate = gate, o.beyond = 8, o.slot_wait = 5000;
    Options plain = o;
    plain.guess = plain.gate = false;
    Image session;
    // The tokens of a forward and what each layer routes then.
    const std::vector<int64_t> feed = {5, 17, 2, 19, 8};
    std::vector<std::set<uint32_t>> routed(device.shape.qsa.size());
    Image logits, after;
    std::vector<int32_t> next;
    {
        Rig reference(device, plain);  // gone before the other one needs its memory
        play(reference, 3);
        session = reference.save();
        reference.load(session);
        require(reference.d->forward(feed.data(), feed.size(), reference.next, reference.report, reference.why), reference.why);
        next.assign(reference.next, reference.next + feed.size());
        logits = reference.logits(feed.size());
        for (uint32_t l = 0; l < routed.size(); ++l)
            for (uint32_t j = 0; j < feed.size(); ++j)
                for (uint32_t k = 0; k < device.shape.top_k; ++k) routed[l].insert(reference.d->routes(l, j).expert_ids[k]);
        after = reference.save();
    }
    auto r = std::make_unique<Rig>(device, o);
    const auto run = [&] { return r->d->forward(feed.data(), feed.size(), r->next, r->report, r->why); };
    const auto same = [&](const std::string &where) {
        require(std::equal(next.begin(), next.end(), r->next) && r->logits(feed.size()) == logits, where + ": other logits");
        require(r->save() == after, where + ": another session");
        r->idle(where);
    };
    const auto again = [&](const std::string &where) {
        r->faults.disarm();
        r->load(session);
        require(run(), where + ": " + r->why);
        same(where);
    };
    // Also teaches the guesses what the feed routes.
    play(*r, 3);
    for (int i = 0; i < 3; ++i) again("before the faults");

    // Fills the cache with other experts, so that those of the feed have to be read.
    const std::vector<int64_t> others = {3, 40, 77, 101, 58, 23, 90, 66};
    const auto flush = [&] {
        r->load(session);
        require(r->d->forward(others.data(), others.size(), r->next, r->report, r->why), r->why);
        r->load(session);
    };
    using Kind = cache::ReadFaultKind;
    for (const auto &[kind, arg, name] : {std::tuple<Kind, uint64_t, std::string>{Kind::kError, 0, "error"}, {Kind::kShort, 64, "short"},
                                          {Kind::kFlip, 100, "flip"}, {Kind::kStall, 2500, "slow"}, {Kind::kStall, 7000, "lost"}}) {
        if (part != name) continue;
        const bool breaks = kind != Kind::kStall;
        const uint32_t turns = breaks ? 8 : 4;
        uint32_t guessed = 0, failed = 0, late = 0;
        for (uint32_t turn = 0; turn < turns; ++turn) {
            const std::string where = name + " read, turn " + std::to_string(turn);
            flush();
            // What the feed needs and has to read, in the layers that are guessed.
            std::vector<std::pair<uint32_t, uint32_t>> targets;
            for (uint32_t l = 1; l < routed.size(); ++l)
                for (uint32_t e : routed[l])
                    if (r->stream->cache().find({0, l, e}) == cache::kNoSlot) targets.push_back({l, e});
            require(!targets.empty(), "the whole feed is cached");
            const auto [layer, expert] = targets[turn * (targets.size() - 1) / (turns - 1)];
            r->arm(layer, expert, kind, arg);
            const auto before = r->stream->cache().stats();
            const bool ok = run();
            const auto now = r->stream->cache().stats();
            require(r->faults.fired() == 1, where + ": nobody read the expert");
            require(ok || r->why.find("stage load") != std::string::npos, where + ": " + r->why);
            require(name != "slow" || ok, where + ": " + r->why);
            // A failed read that did not end the forward was a guess: the lookup came later and read the expert again.
            guessed += breaks && ok, failed += !ok;
            late += now.late_prefetch_hits > before.late_prefetch_hits;
            require(now.failed_loads - before.failed_loads == uint64_t{breaks}, where + ": wrong count of failed reads");
            if (ok) same(where);
            else r->idle(where);
            again("after " + where);
        }
        require(breaks ? guessed > 0 : late > 0, "the faults missed the guesses");
        std::cout << "PASS " << name << " reads" << (gate ? " with the gate, " : ", ") << guessed << " of guesses, " << late << " with a late guess, "
                  << failed << " of " << turns << " forwards failed and were repeated\n";
        return;
    }

    // A GPU error at the batch of a layer whose guesses are out.
    for (const bool gone : {false, true}) {
        flush();
        uint32_t held = 0;
        const auto at = [&](uint32_t layer) {
            if (layer != 2) return false;
            for (uint32_t s = 0; s < r->stream->config().capacity; ++s) held += r->stream->cache().slot(s).holds;
            return true;
        };
        r->d->set_device_fault([&](uint64_t, uint32_t layer) { return !gone && at(layer); });
        r->d->set_wait_fault([&](uint64_t, uint32_t layer) { return !gone || !at(layer); });
        require(!run(), "a forward survived a GPU error");
        r->d->set_device_fault({}), r->d->set_wait_fault({});
        require(held > 0, "no guess was out at the GPU error");
        r->idle("after a GPU error", gone ? static_cast<uint32_t>(routed[1].size()) : 0);
        if (!gone) again("after a GPU error");
    }
    std::cout << "PASS a GPU error and a lost completion while guesses are out" << (gate ? " with the gate" : "") << "\n";
}

}  // namespace

int main(int argc, char **argv) try {
    // The parts do not depend on each other: cached-N and q4-N with N slots above the least (0, 40), and KIND or KIND-gate
    // for error, short, flip, slow and lost reads and for devices.
    std::cout << std::unitbuf;
    require(argc == 5 || argc == 6, "usage: test_decode_guess kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT [PART]");
    const std::string dir = argv[4], only = argc == 6 ? argv[5] : "", model = argv[3];
    const auto wanted = [&](const std::string &part) { return only.empty() || only == part; };
    std::string why;
    Device device;
    ComputeError err;
    if (!Dispatcher::create(argv[1], "", device.dispatcher, err) || !load_decode_libraries(*device.dispatcher, argv[2], argv[3], err) ||
        !load_forward_libraries(*device.dispatcher, argv[2], argv[3], true, err) ||
        !device.dispatcher->load_library(kDraftLibrary, model.substr(0, model.rfind(".metal")) + "_draft.metal", err))
        throw std::runtime_error(err.format());
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), device.store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, device.shape, err)) throw std::runtime_error(err.format());
    device.shape.ngram_rows = 64;
    bool found = false;
    for (const uint32_t beyond : {0u, 40u})
        for (const bool q4 : {true, false})
            if (wanted((q4 ? "q4-" : "cached-") + std::to_string(beyond))) found = true, check_output(device, q4, beyond);
    for (const bool gate : {false, true})
        for (const std::string kind : {"error", "short", "flip", "slow", "lost", "devices"})
            if (wanted(gate ? kind + "-gate" : kind)) found = true, check_failures(device, gate, kind);
    require(found, "no part " + only);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
