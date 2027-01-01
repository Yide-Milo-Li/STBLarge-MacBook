// The slot count of an elastic expert cache (metal/engine/elastic_policy.h) on made-up memory traces.
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/engine/elastic_policy.h"

using namespace stbl::metal::engine;

namespace {

constexpr double kGiB = 1ull << 30;
constexpr uint64_t kSlotBytes = 4374528 + 116160;
constexpr uint32_t kLeast = 3927, kMost = 5120, kStep = 64;

uint64_t gib(double v) { return static_cast<uint64_t>(std::max(v, 0.0) * kGiB); }

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

ElasticLimits limits(double reserve = 4) {
    ElasticLimits l;
    l.least = kLeast, l.most = kMost, l.step = kStep, l.slot_bytes = kSlotBytes, l.reserve = gib(reserve);
    return l;
}

// 48 GiB, the engine with its slots, other programs that take what `others` says, and cached files in part of
// the rest. Files give way to a program, but a program that takes the last free memory also gets pages
// compressed, as was seen on a Mac.
struct Machine {
    std::function<double(double)> others;  // GiB at a second
    double files = 6, engine = 4, extra = 0;
    uint64_t compressions = 0;
    MemorySample sample(double now) {
        double free = 48 - others(now) - files - engine - extra - kLeast * double(kSlotBytes) / kGiB;
        if (free < 0.6) {
            const double lacks = 0.6 - free, dropped = std::min(files, lacks);
            files -= dropped;
            free += dropped;
            compressions += static_cast<uint64_t>(lacks * kGiB / 4 / ElasticPolicy::kPageBytes) + 1;
        }
        MemorySample m;
        m.free = gib(free), m.file_backed = gib(files), m.compressions = compressions;
        m.pressure = 1;
        return m;
    }
};

struct Run {
    std::vector<uint32_t> slots;     // by second
    std::vector<ElasticReason> why;  // the same
    uint64_t compressions = 0;
    int last_compression = -1;       // the second
    int turns = 0;                   // times it began to grow again after giving slots back
    uint32_t at(size_t second) const { return slots.at(second); }
};

// One sample a second. Every result must be one that the cache can have.
Run play(const ElasticLimits &l, Machine machine, int seconds) {
    ElasticPolicy policy(l);
    Run run;
    uint32_t slots = l.least, earlier = slots;
    bool down = false;
    for (int t = 0; t < seconds; ++t) {
        ElasticSample s;
        s.seconds = 1000 + t;
        // What was given back still counts as used in the next sample.
        machine.extra = (std::max(slots, earlier) - l.least) * double(l.slot_bytes) / kGiB;
        earlier = slots;
        const uint64_t before = machine.compressions;
        s.memory = machine.sample(t);
        if (machine.compressions > before) run.last_compression = t;
        s.slots = slots, s.full = true, s.misses = uint64_t(t) * 500;
        const uint32_t next = policy.next(s);
        check(next >= l.least && next <= l.most, "outside the limits");
        check((next - l.least) % l.step == 0 || next == l.most, "not whole segments");
        check(next <= slots + l.step, "more than one step up");
        check(next >= slots || policy.reason() != ElasticReason::kNone, "fewer slots without a reason");
        if (next > slots && down) ++run.turns;
        if (next != slots) down = next < slots;
        slots = next;
        run.slots.push_back(slots), run.why.push_back(policy.reason());
    }
    run.compressions = machine.compressions;
    return run;
}

void plentiful() {
    const Run r = play(limits(), {[](double) { return 2.0; }}, 120);
    // 1,193 more slots are 19 steps, two seconds each after the first five.
    check(r.at(4) == kLeast && r.at(5) == kLeast + kStep && r.at(6) == r.at(5) && r.at(41) == kMost && r.slots.back() == kMost,
          "did not grow step by step to the ceiling");
    check(!r.compressions, "compressed with plenty of memory");
    ElasticLimits odd = limits();
    odd.most = kLeast + 2 * kStep + 5;
    check(play(odd, {[](double) { return 2.0; }}, 60).slots.back() == odd.most, "the last, smaller segment");
}

void filling() {
    // Another program takes 50 MiB a second until nothing is left for extra slots.
    const Run r = play(limits(), {[](double t) { return 2 + std::min(t, 375.0) * 0.05; }}, 450);
    uint32_t top = 0;
    for (size_t t = 1; t < r.slots.size(); ++t) {
        top = std::max(top, r.at(t));
        if (t > 200) check(r.at(t) <= r.at(t - 1), "grew while memory ran out");
    }
    check(top > kLeast + 10 * kStep && r.slots.back() == kLeast, "the slots did not follow the memory");
    check(!r.compressions, "slots went back too late");
    for (size_t t = 1; t < r.slots.size(); ++t) {
        if (r.at(t) >= r.at(t - 1)) continue;
        check(r.why[t] == ElasticReason::kReserve, "wrong reason");
        check(r.at(t + 1) == r.at(t), "gave back twice for the same memory");
    }
}

void sudden() {
    // Another program takes many GiB within a second. Half goes back at once and is enough for 12.5 GiB.
    const Run r = play(limits(), {[](double t) { return t < 100 ? 4.0 : 16.5; }}, 300);
    check(r.at(99) == kMost && r.at(100) <= kLeast + (kMost - kLeast) / 2, "half at once");
    check(r.last_compression == 100 && r.why[100] == ElasticReason::kCompression, "one step was not enough");
    for (size_t t = 101; t < 130; ++t) check(r.at(t) == r.at(100), "grew right after trouble");
    // With 22 GiB and few files to drop it takes some more seconds and nearly everything.
    const Run hard = play(limits(), {[](double t) { return t < 100 ? 4.0 : 26.0; }, 1}, 300);
    check(hard.at(104) <= kLeast + 2 * kStep && hard.last_compression <= 103,
          std::to_string(hard.at(104) - kLeast) + " extra slots, compressing for " + std::to_string(hard.last_compression - 99) + " s");
    for (size_t t = 105; t < 200; ++t) check(hard.at(t) <= hard.at(t - 1), "grew without room");
}

void oscillating() {
    // A program that takes and frees 12.5 GiB every 40 seconds, for two hours. Steps back up become rare.
    const Run r = play(limits(), {[](double t) { return std::fmod(t, 80) < 40 ? 4.0 : 16.5; }}, 7200);
    check(r.turns >= 1 && r.turns <= 16, "turned " + std::to_string(r.turns) + " times");
    int late = 0;
    for (size_t t = 3601; t < r.slots.size(); ++t) late += r.at(t) < r.at(t - 1);
    check(late <= 8, "gave slots back " + std::to_string(late) + " times in the second hour");
}

// One sample after a quiet start, from which the policy would grow.
struct Quiet {
    ElasticPolicy policy;
    ElasticSample s;
    explicit Quiet(const ElasticLimits &l, uint32_t slots = kLeast + 10 * kStep) : policy(l) {
        s.seconds = 50, s.slots = slots, s.full = true, s.misses = 100;
        s.memory.free = gib(10), s.memory.file_backed = gib(5);
        s.memory.compressions = 1000, s.memory.swapouts = 10, s.memory.pressure = 1;
        check(policy.next(s) == slots, "the first sample decided");
        s.seconds += 60, s.misses += 1000;
    }
    uint32_t next() { return policy.next(s); }
};

void single_samples() {
    const uint32_t slots = kLeast + 10 * kStep;
    const auto expect = [&](const char *what, uint32_t want, ElasticReason why, const std::function<void(ElasticSample &)> &change,
                            ElasticLimits l = limits()) {
        Quiet q(l);
        change(q.s);
        const uint32_t got = q.next();
        check(got == want && q.policy.reason() == why, std::string(what) + ": " + std::to_string(int(got) - int(slots)) + " slots, reason " +
                                                           std::to_string(int(q.policy.reason())));
    };
    const auto none = ElasticReason::kNone;
    expect("room", slots + kStep, none, [](auto &) {});
    expect("a free slot", slots, none, [](auto &s) { s.full = false; });
    expect("no misses", slots, none, [](auto &s) { s.misses = 120; });
    expect("little free memory", slots, none, [](auto &s) { s.memory.free = gib(1.7); });
    expect("noise", slots + kStep, none, [](auto &s) { s.memory.compressions += ElasticPolicy::kNoise; });
    expect("compression", slots - 5 * kStep, ElasticReason::kCompression, [](auto &s) { s.memory.compressions += 65; });
    expect("much compression", kLeast, ElasticReason::kCompression, [](auto &s) { s.memory.compressions += 200000; });
    expect("swap", kLeast, ElasticReason::kSwap, [](auto &s) { ++s.memory.swapouts; });
    expect("a warning", slots - 5 * kStep, ElasticReason::kPressure, [](auto &s) { s.memory.pressure = 2; });
    expect("critical", kLeast, ElasticReason::kPressure, [](auto &s) { s.memory.pressure = 4; });
    expect("unknown pressure", slots + kStep, none, [](auto &s) { s.memory.pressure = 0; });
    expect("no free memory", slots - 3 * kStep, ElasticReason::kReserve, [](auto &s) { s.memory.free = gib(0.9); });
    // The reserve holds free and file-backed memory, 15 GiB here. Below it the missing bytes come back.
    expect("a large reserve", slots, none, [](auto &) {}, limits(14));
    expect("below the reserve", slots - 4 * kStep, ElasticReason::kReserve, [](auto &) {}, limits(16));
    expect("buffers still to fill", slots, none, [](auto &s) { s.uncommitted = gib(10); });
    expect("too much still to fill", slots - 4 * kStep, ElasticReason::kReserve, [](auto &s) { s.uncommitted = gib(12); });
    ElasticLimits open = limits();
    open.free_floor = 0;
    expect("no floor", slots + kStep, none, [](auto &s) { s.memory.free = gib(0.3); s.memory.file_backed = gib(9); }, open);
    expect("counters that start over", slots + kStep, none, [](auto &s) { s.memory.compressions = s.memory.swapouts = 0; });
    // With nothing to give back there is still no growth for a while.
    Quiet q(limits(), kLeast);
    ++q.s.memory.swapouts;
    check(q.next() == kLeast && q.policy.reason() == ElasticReason::kSwap, "gave up the opening slots");
    q.s.seconds += 20, q.s.misses += 1000;
    check(q.next() == kLeast, "grew during the pause");
    q.s.seconds += 11, q.s.misses += 1000;
    check(q.next() == kLeast + kStep, "did not grow after the pause");
    q.policy.refused(q.s.seconds);
    q.s.seconds += 20, q.s.misses += 1000;
    check(q.next() == kLeast, "asked again right after a refusal");
}

}  // namespace

int main() try {
    plentiful();
    filling();
    sudden();
    oscillating();
    single_samples();
    std::cout << "PASS elastic policy\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
