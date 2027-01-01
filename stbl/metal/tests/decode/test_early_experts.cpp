// Early batches: a layer's experts that are ready run while its other experts are read. Against a
// converted decode --write-fixture checkpoint, every vector, the logits and the session must be those of
// a decoder without early batches, and every failure around one must leave no slot pinned.
#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static bool in_flight(const Qwen4Decoder &d) { return d.early_.in_flight(); }
    static bool in_flight(const MtpDecoder &m) { return m.layer_.early_.in_flight(); }
    static const EarlyExperts &early(const MtpDecoder &m) { return m.layer_.early_total_; }
    static const RouteSelection &routes(const MtpDecoder &m) { return m.layer_.routes_[0]; }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

using Image = std::vector<uint8_t>;
constexpr int64_t kTokens[] = {1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 4, 30, 6, 17, 2, 19, 8, 22, 5, 10, 13};
constexpr uint32_t kPrefix = 13;  // far enough for the QSA layers to select blocks

void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

Image bytes(const DeviceBuffer &b) {
    const auto *p = static_cast<const uint8_t *>(b.contents());
    return {p, p + b.bytes()};
}

// Which of a layer's experts are in the cache before the forward, by their place in the union.
using Ready = bool (*)(size_t at, size_t count);
bool alternate(size_t at, size_t) { return at % 2 == 0; }
bool all_but_last(size_t at, size_t count) { return at + 1 < count; }
bool only_last(size_t at, size_t count) { return at + 1 == count; }
bool none(size_t, size_t) { return false; }
bool all(size_t, size_t) { return true; }

struct Device {
    std::unique_ptr<Dispatcher> dispatcher;
    std::unique_ptr<weights::WeightStore> store;
    ModelShape shape;
};

struct Options {
    uint32_t early = 1, trace = kMoeTraceNone, drafts = 0;
    int64_t slot_wait = 20000;
};

// A decoder with an empty cache that has room for every expert, so only warm() decides what is ready.
struct Rig {
    const ModelShape &s;
    cache::FaultSource faults;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> d;
    MtpDecoder *head = nullptr;
    DecodeTokenReport report;
    std::string why;
    int32_t next[kForwardWidth];

    Rig(Device &device, Options o) : s(device.shape) {
        ExpertStreamConfig cfg;
        cfg.shape = {int32_t(s.hidden), int32_t(s.inter), s.experts, s.top_k};
        cfg.forward_width = kForwardWidth;
        cfg.include_mtp = true;
        cfg.capacity = (s.qsa.size() + 1) * s.experts;
        cfg.sample_store = false;
        cfg.fault_source = &faults;
        require(ExpertStream::open(*device.dispatcher, *device.store, cfg, stream, why), why);
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(*device.dispatcher, *device.store, s, staged, err)) throw std::runtime_error(err.format());
        Qwen4DecoderConfig options;
        options.context = 32;
        options.slot_wait_ms = o.slot_wait;
        options.moe_trace = o.trace;
        options.early_jobs = o.early;
        require(Qwen4Decoder::open(*device.dispatcher, *device.store, *stream, std::move(staged), options, d, why), why);
        reference::MtpConfig mtp;
        if (o.drafts) mtp.drafts = o.drafts;
        auto owned = std::make_unique<MtpDecoder>(*d, *device.store, mtp);
        head = owned.get();
        d->attach_mtp(std::move(owned), false);
    }

    // One position runs the kernels of a single step, `columns` runs those of a forward.
    bool feed(uint32_t first, uint32_t count, bool columns = true) {
        return columns ? d->forward(kTokens + first, count, next, report, why) : d->step(kTokens[first], next[0], report, why);
    }
    void warm(const std::vector<uint64_t> &keys) { require(stream->cache().warm(keys.data(), int(keys.size()), why) >= 0, why); }
    void load(const Image &session) { d->load_state(session.data(), session.size()); }
    Image save() {
        Image image(d->state_size());
        require(d->save_state(image.data(), image.size()) == image.size(), "short save");
        return image;
    }
    void arm(uint32_t group, uint32_t layer, uint32_t expert, cache::ReadFaultKind kind, uint64_t arg = 0) {
        const auto &src = stream->catalog().entry({group, layer, expert})->source;
        faults.arm({kind, src.file, src.offset, stream->catalog().slot_bytes(), arg, 1});
    }
    // Nothing of a failed or finished call may still use a slot or run.
    void idle(uint32_t quarantined = 0) {
        require(!DecoderFaultTest::in_flight(*d) && !DecoderFaultTest::in_flight(*head), "an early batch still runs");
        auto &c = stream->cache();
        c.drain();
        require(c.stats().quarantined_slots == quarantined, "wrong quarantine count " + std::to_string(c.stats().quarantined_slots));
        for (uint32_t i = 0; i < c.config().capacity; ++i) {
            const auto info = c.slot(i);
            require(!info.pins && !info.waiters && !info.holds, "leaked pin, waiter or hold");
        }
    }
};

// The forward under test and what it has to give.
struct Case {
    uint32_t count;
    bool columns;
    Image session;                              // before it
    std::vector<std::vector<uint32_t>> unions;  // by layer, in the order of the lease
    std::vector<std::map<uint32_t, uint32_t>> jobs;
    std::vector<int32_t> next;
    Image logits, after;

    std::vector<uint64_t> keys(Ready ready) const {
        std::vector<uint64_t> out;
        for (size_t l = 0; l < unions.size(); ++l)
            for (size_t i = 0; i < unions[l].size(); ++i)
                if (ready(i, unions[l].size())) out.push_back(uint64_t{l} << 32 | unions[l][i]);
        return out;
    }
    // What the early batches of the whole forward hold, given the least jobs of one.
    EarlyExperts expected(Ready ready, uint32_t least) const {
        EarlyExperts e;
        for (size_t l = 0; l < unions.size(); ++l) {
            uint32_t experts = 0, n = 0;
            for (size_t i = 0; i < unions[l].size(); ++i)
                if (ready(i, unions[l].size())) ++experts, n += jobs[l].at(unions[l][i]);
            if (!least || experts == unions[l].size() || n < least) continue;
            ++e.batches, e.experts += experts, e.jobs += n;
        }
        return e;
    }
    void check(Rig &r, const std::string &where) const {
        require(std::equal(next.begin(), next.end(), r.next), where + ": another prediction");
        require(!memcmp(r.d->logits(), logits.data(), logits.size()), where + ": other logits");
        require(r.save() == after, where + ": another session");
    }
};

Case make_case(Rig &reference, const Image &session, uint32_t count, bool columns) {
    Case c{count, columns, session, {}, {}, {}, {}, {}};
    reference.load(session);
    require(reference.feed(kPrefix, count, columns), reference.why);
    const auto layers = reference.s.qsa.size();
    c.unions.resize(layers), c.jobs.resize(layers);
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t j = 0; j < count; ++j) {
            const auto &row = reference.d->routes(l, j);
            for (uint32_t k = 0; k < row.top_k; ++k)
                if (!c.jobs[l][row.expert_ids[k]]++) c.unions[l].push_back(row.expert_ids[k]);
        }
    }
    c.next.assign(reference.next, reference.next + count);
    const auto *p = reinterpret_cast<const uint8_t *>(reference.d->logits());
    c.logits.assign(p, p + size_t{count} * reference.s.vocab * 2);
    c.after = reference.save();
    return c;
}

void check_same(Device &device, const Case &c, Ready ready, Options o, const std::string &where) {
    Image work[2];
    DecodeTokenReport reports[2];
    for (const bool on : {false, true}) {
        Options options = o;
        if (!on) options.early = 0;
        Rig r(device, options);
        r.load(c.session);
        r.warm(c.keys(ready));
        uint32_t calls = 0;
        r.d->set_commit_hook([&](auto, auto, auto, const auto &) { ++calls; });
        require(r.feed(kPrefix, c.count, c.columns), r.why);
        r.d->set_commit_hook({});
        work[on] = bytes(r.d->work());
        reports[on] = r.report;
        r.idle();
        const auto want = c.expected(ready, options.early);
        const auto &e = r.report.early;
        require(e.batches == want.batches && e.experts == want.experts && e.jobs == want.jobs,
                where + ": " + std::to_string(e.batches) + " early batches with " + std::to_string(e.jobs) + " jobs, expected " +
                    std::to_string(want.batches) + " with " + std::to_string(want.jobs));
        require(calls == c.unions.size() + e.batches, where + ": a commit without its hook");
        c.check(r, where);
    }
    require(work[0] == work[1], where + ": an intermediate vector differs");
    require(reports[0].batches == reports[1].batches && reports[0].stalled_layers == reports[1].stalled_layers &&
                reports[0].hits == reports[1].hits && reports[0].demand_misses == reports[1].demand_misses,
            where + ": other batches or lookups");
    // Nothing is computed twice: only a split SwiGLU adds dispatches, at most one a run of ranks.
    const uint32_t added = reports[1].dispatches - reports[0].dispatches;
    require(added <= c.count * c.unions.size() * device.shape.top_k && (added > 0) == (c.expected(ready, o.early).batches > 0),
            where + ": " + std::to_string(added) + " more dispatches");
}

// A layer whose batch also splits at the QSA selection would call the hooks once more in between.
constexpr uint32_t kLayer = 1;

void check_failures(Device &device, const Case &c, bool allocations) {
    const auto late = c.unions[kLayer][1];  // not ready under `alternate`
    const auto keys = c.keys(alternate);
    const auto slots = static_cast<uint32_t>(c.unions[kLayer].size());
    Options options;
    options.slot_wait = 1500;
    std::unique_ptr<Rig> r;
    const auto reopen = [&] {
        r.reset();  // before the next one needs its memory
        r = std::make_unique<Rig>(device, options);
        r->load(c.session);
        r->warm(keys);
    };
    const auto run = [&] { return r->feed(kPrefix, c.count, c.columns); };
    const auto refused = [&](const std::string &reason, uint32_t quarantined = 0) {
        bool ok = false;
        std::string what;
        try {
            ok = run();
            what = r->why;
        } catch (const std::exception &e) {
            what = e.what();
        }
        r->d->set_commit_hook({}), r->d->set_wait_fault({}), r->d->set_device_fault({});
        require(!ok && what.find(reason) != std::string::npos, "expected \"" + reason + "\", got \"" + (ok ? "success" : what) + "\"");
        r->idle(quarantined);
        r->faults.disarm();
    };
    const auto recovers = [&](const std::string &where) {
        r->load(c.session);
        require(run(), r->why);
        c.check(*r, where);
        r->idle();
    };

    // Every allocation of this thread from the batch before the early one on. One that fails once a batch
    // is committed and its wait allocates leaves the completion unknown.
    if (allocations) {
        uint32_t failures = 0, lost = 0;
        for (int64_t allowed = 0;; allowed += 1 + allowed / 5) {
            reopen();  // for the slots that are ready, which the run before has changed
            r->d->set_wait_fault([&](uint64_t, uint32_t layer) {
                if (layer == kLayer && allocations_left < 0) allocations_left = allowed;
                return true;
            });
            bool ok = false;
            try {
                ok = run();
            } catch (const std::bad_alloc &) {
            }
            const bool hit = allocations_left < 0;
            allocations_left = -1;
            r->d->set_wait_fault({});
            if (ok && !hit) break;
            require(!ok, "a forward survived a failed allocation");
            ++failures;
            try {
                r->d->restart();
                r->idle();
            } catch (const std::runtime_error &e) {
                if (std::string(e.what()).find("not reported") == std::string::npos) throw;
                ++lost;
            }
        }
        require(failures > 10, "the early batch allocated nothing");
        std::cout << "PASS " << failures << " failed allocations, " << lost << " with an unknown completion\n";
        return;
    }

    // The reads that the early batch runs beside.
    reopen();
    r->arm(0, kLayer, late, cache::ReadFaultKind::kError);
    refused("stage load");
    recovers("after a failed read");
    reopen();
    r->arm(0, kLayer, late, cache::ReadFaultKind::kStall, 2500);
    refused("timed out");
    recovers("after a late read");

    // A stalled read that lands in time. The time after an early batch counts, unless it ran even longer.
    reopen();
    r->arm(0, kLayer, late, cache::ReadFaultKind::kStall, 300);
    require(run() && r->faults.fired() == 1, r->why);
    require((r->report.early.idle_us > 0.0) == (r->report.early.overtaken < r->report.early.batches),
            "the idle time after an early batch is not counted");
    c.check(*r, "with a stalled read");
    r->idle();

    // Errors of the batch that uses the results (call 1 at this layer) and of the early batch (call 2).
    for (const uint32_t which : {1u, 2u}) {
        const std::string name = which == 1 ? "the batch behind it" : "the early batch";
        uint32_t calls = 0;
        reopen();
        r->d->set_device_fault([&](uint64_t, uint32_t layer) { return layer == kLayer + 1 && ++calls == which; });
        refused("GPU reported an error");
        recovers("after a GPU error of " + name);
        for (const bool throws : {false, true}) {
            calls = 0;
            reopen();
            r->d->set_wait_fault([&](uint64_t, uint32_t layer) {
                if (layer != kLayer + 1 || ++calls != which) return true;
                if (throws) throw std::runtime_error("lost wait");
                return false;
            });
            refused(throws ? "lost wait" : "completion was not reported", slots);
            bool held = false;
            try {
                r->d->restart();
            } catch (const std::runtime_error &e) {
                held = std::string(e.what()).find("not reported") != std::string::npos;
            }
            require(held, "a restart followed a lost completion of " + name);
        }
    }

    // Bindings replaced between encode and commit, for either batch, once and twice.
    for (const bool early : {true, false}) {
        for (const uint32_t times : {1u, 2u}) {
            uint32_t done = 0;
            reopen();
            r->d->set_commit_hook([&](uint64_t, uint32_t layer, uint32_t attempt, const std::vector<ReadyExpertSlot> &now) {
                if (layer != kLayer || (now.size() < slots) != early || attempt >= times) return;
                std::string refusal;
                require(!r->d->release_routes(refusal) && refusal.find("has not completed") != std::string::npos,
                        "slots were released under a batch");
                // The early batch still reads the first slot while the one behind it is committed. Only a
                // slot that had to be read can be bound again then.
                const auto &slot = early ? now.front() : *std::find_if(now.begin(), now.end(), [&](const auto &x) { return x.expert_id == late; });
                const auto &b = r->stream->catalog().entry({0, layer, slot.expert_id})->blocks[0];
                ComputeError err;
                require(device.dispatcher->bind_f11_k_block(const_cast<DeviceBuffer &>(r->stream->slots()),
                                                            {slot.gate_up.weights_slice.offset_bytes, b.rows, b.k, b.exception_base,
                                                             b.exception_length},
                                                            r->stream->config().block_check, err), err.format());
                ++done;
            });
            if (times == 2) {
                refused("stage commit");
            } else {
                require(run() && r->report.rebuilt_batches == 1, "a stale binding was not rebuilt once: " + r->why);
                r->d->set_commit_hook({});
                c.check(*r, "after a rebuilt batch");
                r->idle();
            }
            require(done == times, "missing injection");
        }
    }

    // An exception before either commit.
    for (const uint32_t which : {1u, 2u}) {
        uint32_t calls = 0;
        reopen();
        r->d->set_commit_hook([&](uint64_t, uint32_t layer, uint32_t, const auto &) {
            if (layer == kLayer && ++calls == which) throw std::runtime_error("before commit");
        });
        refused("before commit");
        recovers("after an exception before a commit");
    }
}

void check_drafts(Device &device, const Image &session) {
    std::vector<int64_t> history(kTokens, kTokens + kPrefix);
    std::vector<uint64_t> even;
    for (uint32_t e = 0; e < device.shape.experts; e += 2) even.push_back(uint64_t{device.shape.qsa.size()} << 32 | e);
    std::vector<reference::DraftPrediction> expected;
    RouteSelection first;
    const auto match = [&](const std::vector<reference::DraftPrediction> &actual) {
        require(actual.size() == expected.size() && actual.size() > 1, "wrong number of drafts");
        for (size_t i = 0; i < actual.size(); ++i)
            require(actual[i].token == expected[i].token && actual[i].alternate == expected[i].alternate &&
                        actual[i].margin == expected[i].margin, "another draft");
    };
    const auto open = [&](Options o) {
        auto r = std::make_unique<Rig>(device, o);
        r->load(session);
        r->warm(even);
        return r;
    };
    const auto draft = [&](Rig &r) { return r.head->draft(history, int(kTokens[kPrefix]), nullptr); };
    {
        auto r = open({0, kMoeTraceNone, 1});
        draft(*r);
        first = DecoderFaultTest::routes(*r->head);
        auto all = open({0, kMoeTraceNone});
        expected = draft(*all);
        require(!DecoderFaultTest::early(*all->head).batches, "an early batch without the option");
    }
    {
        auto r = open({});
        match(draft(*r));
        require(DecoderFaultTest::early(*r->head).batches > 0, "no draft had an early batch");
        r->idle();
    }
    // The first draft needs a read and has an early batch beside it.
    const auto odd = std::find_if(first.expert_ids, first.expert_ids + first.top_k, [](uint32_t e) { return e % 2; });
    require(odd != first.expert_ids + first.top_k && std::any_of(first.expert_ids, first.expert_ids + first.top_k, [](uint32_t e) { return e % 2 == 0; }),
            "the fixture's first draft does not mix ready and missing experts");
    const auto fails = [&](Rig &r, const std::string &reason) {
        std::string what;
        try {
            draft(r);
        } catch (const std::exception &e) {
            what = e.what();
        }
        r.d->set_wait_fault({}), r.d->set_device_fault({});
        require(what.find(reason) != std::string::npos, "expected \"" + reason + "\", got \"" + what + "\"");
    };
    Options options;
    options.slot_wait = 1500;
    for (const bool stalls : {false, true}) {
        auto r = open(options);
        r->arm(1, 0, *odd, stalls ? cache::ReadFaultKind::kStall : cache::ReadFaultKind::kError, 2500);
        fails(*r, stalls ? "timed out" : "read failed");
        r->idle();
        r->faults.disarm();
        r->load(session);
        match(draft(*r));
        r->idle();
    }
    const uint32_t at = static_cast<uint32_t>(device.shape.qsa.size()) + 1;
    uint32_t calls = 0;
    auto r = open(options);
    r->d->set_device_fault([&](uint64_t, uint32_t layer) { return layer == at && ++calls == 2; });
    fails(*r, "GPU reported an error");
    r->idle();
    r->load(session);
    match(draft(*r));
    calls = 0;
    r = open(options);
    r->d->set_wait_fault([&](uint64_t, uint32_t layer) { return layer != at || ++calls != 2; });
    fails(*r, "completion was not reported");
    r->idle(device.shape.top_k);
    require(r->head->failed(), "a draft head went on after a lost completion");
}

}  // namespace

int main(int argc, char **argv) try {
    // The parts do not depend on each other: same-N, failures-N and allocations-N for case N (0 a step, 1 to 8
    // a width), and drafts.
    require(argc == 5 || argc == 6, "usage: test_early_experts kernels.metal kernels_dense.metal kernels_qwen4.metal CKPT [PART]");
    const std::string dir = argv[4], only = argc == 6 ? argv[5] : "";
    const auto wanted = [&](const std::string &part) { return only.empty() || only == part; };
    std::string why;
    Device device;
    ComputeError err;
    if (!Dispatcher::create(argv[1], "", device.dispatcher, err) || !load_decode_libraries(*device.dispatcher, argv[2], argv[3], err) ||
        !load_forward_libraries(*device.dispatcher, argv[2], argv[3], true, err)) throw std::runtime_error(err.format());
    weights::Error we;
    if (!weights::WeightStore::open(dir, {dir + ".f11", dir + ".f11res"}, weights::qwen4_moe_registry_spec(), device.store, we))
        throw std::runtime_error(we.format());
    CkptMeta meta;
    require(meta.open(dir, why), why);
    if (!config_shape(meta, device.shape, err)) throw std::runtime_error(err.format());
    device.shape.ngram_rows = 64;

    Image session;
    std::vector<Case> cases;
    {
        Rig reference(device, {0});
        require(reference.feed(0, kForwardWidth) && reference.feed(kForwardWidth, kPrefix - kForwardWidth), reference.why);
        session = reference.save();
        cases.push_back(make_case(reference, session, 1, false));
        for (uint32_t width = 1; width <= kForwardWidth; ++width) cases.push_back(make_case(reference, session, width, true));
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        if (!wanted("same-" + std::to_string(i))) continue;
        const Case &c = cases[i];
        const std::string name = c.columns ? "width " + std::to_string(c.count) : "a step";
        check_same(device, c, alternate, {}, name);
        check_same(device, c, all_but_last, {}, name + ", one missing");
        check_same(device, c, only_last, {}, name + ", one ready");
        std::cout << "PASS " << name << " with early batches: the same vectors, logits and session\n";
        if (c.count % 3 != 1) continue;
        check_same(device, c, none, {}, name + ", none ready");
        check_same(device, c, all, {}, name + ", all ready");
        check_same(device, c, alternate, {1, kMoeTraceF32 | kMoeTraceTerms | kMoeTraceGated}, name + ", traced");
        // Exactly the jobs of one layer's early batch, and one more.
        const auto jobs = static_cast<uint32_t>(c.expected(alternate, 1).jobs / c.unions.size());
        check_same(device, c, alternate, {jobs}, name + ", at the minimum");
        check_same(device, c, alternate, {jobs + 64}, name + ", below the minimum");
        std::cout << "PASS " << name << " traced, and around the minimum of jobs\n";
    }
    for (const size_t i : {0, 3})
        if (wanted("allocations-" + std::to_string(i))) check_failures(device, cases[i], true);
    for (const size_t i : {0, 3, 8}) {
        if (!wanted("failures-" + std::to_string(i))) continue;
        check_failures(device, cases[i], false);
        std::cout << "PASS case " << i << ": failed and late reads, GPU errors, lost completions, stale bindings and exceptions\n";
    }
    if (wanted("drafts")) {
        check_drafts(device, session);
        std::cout << "PASS drafts with early batches, and their failures\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
