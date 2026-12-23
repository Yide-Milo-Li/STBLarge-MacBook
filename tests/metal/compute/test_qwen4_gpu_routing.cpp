#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>

#include "qwen4_gpu_routing_cases.h"
#include "models/qwen4_moe/metal/routing_exp.h"

#ifdef QWEN4_ROUTING_DEVICE
#include "metal/compute/benchmark_lock.h"
#endif

namespace {

using namespace qwen4_routing_test;

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(#call); } while (0)

struct Differences {
    size_t status = 0, ids = 0, slots = 0, weights = 0;
    std::map<std::string, size_t> fixtures;  // differing words by fixture name
    bool ok() const { return !status && !ids && !slots && !weights; }

    void compare(const Case &test, const Packet &expected, const Packet &actual, bool report = true) {
        auto mismatch = [&](size_t &count, const char *field, size_t i, size_t word) {
            if (report && count < 4) {
                std::fprintf(stderr, "%s width=%u experts=%u K=%u %s[%zu] cpu=0x%08x gpu=0x%08x\n",
                             test.name.c_str(), test.shape.columns, test.shape.experts, test.shape.k,
                             field, i, expected[word], actual[word]);
            }
            ++count;
            ++fixtures[test.name];
        };
        REQUIRE(actual.size() == test.shape.packet_words());
        if (actual[0] != expected[0]) mismatch(status, "count/rejection", 0, 0);
        if ((actual[0] | expected[0]) & kGpuRouteRejected) return;
        for (size_t i = 0; i < test.shape.pairs(); ++i) {
            const size_t at = 1 + test.shape.pairs() + 2 * i;
            if (actual[1 + i] != expected[1 + i]) mismatch(ids, "union", i, 1 + i);
            if (actual[at] != expected[at]) mismatch(slots, "slot", i, at);
            if (actual[at + 1] != expected[at + 1]) mismatch(weights, "weight", i, at + 1);
        }
    }
};

void host_checks() {
    for (auto s : {GpuRoutingShape{0, 256, 8}, {9, 256, 8}, {1, 0, 1}, {1, 33, 1},
                   {1, 1056, 8}, {1, 256, 0}, {1, 256, 9}})
        REQUIRE(!s.valid());

    Case tied{"mutations", {2, 256, 8}, std::vector<uint16_t>(512)};
    const Packet expected = reference(tied);
    const uint32_t order[] = {7, 6, 4, 5, 1, 0, 2, 3};
    REQUIRE(expected[0] == 8 && std::equal(order, order + 8, expected.begin() + 1));
    const size_t second = 1 + tied.shape.pairs() + 2 * 8;
    REQUIRE(expected[second] == 0 && expected[second + 1] == 0x3e000000u);
    Differences diff;
    diff.compare(tied, expected, expected);
    REQUIRE(diff.ok());
    for (size_t word : {size_t(0), size_t(1), second, second + 1}) {
        Packet changed = expected;
        changed[word] ^= 1u;
        diff.compare(tied, expected, changed, false);
    }
    REQUIRE(diff.status == 1 && diff.ids == 1 && diff.slots == 1 && diff.weights == 1);

    // The reason for a rejection is part of the packet too.
    Case wide{"mutations", {1, 32, 1}, std::vector<uint16_t>(32), kGpuRouteRejected | kGpuRouteUnderflow};
    wide.logits[31] = f32_to_bf16_rne(-80.5f);
    const Packet rejected = reference(wide);
    Packet changed(wide.shape.packet_words());
    changed[0] = rejected[0] ^ kGpuRouteUnderflow;
    diff.compare(wide, rejected, changed, false);
    REQUIRE(diff.status == 2 && diff.fixtures.at("mutations") == 5);

    // The accepted span keeps the smallest score of the largest row normal.
    REQUIRE(std::exp(kGpuRoutingMinExpArg) / float(kMaxRouterExperts) > 1.25f * FLT_MIN);
}

#ifdef QWEN4_ROUTING_DEVICE

using Clock = std::chrono::steady_clock;
struct Totals {
    double encode = 0, wait = 0, gpu = 0, read = 0;
    unsigned n = 0;
};

void device_checks(Dispatcher &d, const DeviceBuffer &table) {
    ComputeError err;
    const GpuRoutingShape s{1, 256, 8};
    DeviceBuffer x, rows, packet, small;
    REQUIRE(d.alloc_shared(s.logits_bytes(), x, err));
    REQUIRE(d.alloc_shared(s.rows_bytes(), rows, err));
    REQUIRE(d.alloc_shared(s.packet_words() * sizeof(uint32_t), packet, err));
    REQUIRE(d.alloc_shared(4, small, err));
    auto refuses = [&](GpuRoutingShape shape, const DeviceBuffer &input, const DeviceBuffer &scratch,
                       const DeviceBuffer &out, const char *field) {
        CommandBatch batch;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(!encode_gpu_routing(d, batch, shape, table, input, scratch, out, err));
        REQUIRE(err.field == field);
    };
    refuses({9, 256, 8}, x, rows, packet, "shape");
    refuses(s, small, rows, packet, "buffer");
    refuses(s, x, small, packet, "buffer");
    refuses(s, x, rows, small, "buffer");
    refuses(s, x, rows, x, "buffers");
    refuses(s, x, x, packet, "buffers");
    refuses(s, x, rows, rows, "buffers");
    refuses(s, x, rows, table, "buffers");
    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    REQUIRE(!encode_gpu_routing(d, batch, s, small, x, rows, packet, err));
    REQUIRE(err.field == "buffer");
}

void run(Dispatcher &d, const DeviceBuffer &table, const Case &test, const Packet &expected, Differences &diff, Totals *totals) {
    ComputeError err;
    DeviceBuffer x, rows, packet;
    const auto s = test.shape;
    Packet actual(s.packet_words());
    const size_t bytes = actual.size() * sizeof(uint32_t);
    if (!d.alloc_shared(s.logits_bytes(), x, err) || !d.alloc_shared(s.rows_bytes(), rows, err) ||
        !d.alloc_shared(bytes, packet, err)) throw std::runtime_error(err.format());
    std::memcpy(x.contents(), test.logits.data(), s.logits_bytes());

    // Time only the Qwen4 random rows. Check warmup and every repetition.
    const bool timed = totals && test.name == "random";
    for (int i = 0; i < (timed ? 11 : 1); ++i) {
        std::memset(packet.contents(), 0xa5, bytes);
        CommandBatch batch;
        GemvTiming timing;
        const auto begin = Clock::now();
        if (!d.begin_batch(batch, err) || !encode_gpu_routing(d, batch, s, table, x, rows, packet, err))
            throw std::runtime_error(err.format());
        const auto encoded = Clock::now();
        if (!d.commit(batch, err) || !d.wait(batch, timing, err)) throw std::runtime_error(err.format());
        const auto completed = Clock::now();
        std::memcpy(actual.data(), packet.contents(), bytes);
        const auto copied = Clock::now();
        REQUIRE(timing.dispatches == 2);
        diff.compare(test, expected, actual);
        if (i) {
            totals->encode += std::chrono::duration<double>(encoded - begin).count();
            totals->wait += std::chrono::duration<double>(completed - encoded).count();
            totals->gpu += timing.gpu_seconds;
            totals->read += std::chrono::duration<double>(copied - completed).count();
            ++totals->n;
        }
    }
}

#endif

}  // namespace

int main(int argc, char **argv) try {
    host_checks();
    const auto fixtures = cases();
#ifdef QWEN4_ROUTING_DEVICE
    const bool check_only = argc == 4 && std::string(argv[1]) == "--check-only";
    REQUIRE(check_only || argc == 3);
    using stbl::metal::BenchmarkLock;
    BenchmarkLock lock;
    if (!lock.acquire(check_only ? BenchmarkLock::Use::Checkpoint : BenchmarkLock::Use::Measurement)) return 2;
    std::unique_ptr<Dispatcher> d;
    ComputeError err;
    if (!Dispatcher::create(argv[argc - 2], "", d, err) ||
        !d->load_library(kGpuRoutingLibrary, argv[argc - 1], err))
        throw std::runtime_error(err.format());
    std::cout << "device=" << d->device_caps().name << " math=" << d->compiler_settings().math_mode
              << " routing_sha256=" << d->library_sha256(kGpuRoutingLibrary) << '\n';
    DeviceBuffer table;
    const auto start = Clock::now();
    if (!prepare_routing_exp(*d, table, err)) throw std::runtime_error(err.format());
    std::cout << "exp_table_bytes=" << table.bytes() << " setup_ms="
              << std::chrono::duration<double, std::milli>(Clock::now() - start).count() << '\n';
    device_checks(*d, table);
    Differences diff;
    Totals totals[kForwardWidth + 1];
    for (const auto &test : fixtures)
        run(*d, table, test, reference(test), diff, check_only ? nullptr : &totals[test.shape.columns]);
    for (uint32_t width = 1; width <= kForwardWidth; ++width) {
        const auto &t = totals[width];
        if (!t.n) continue;
        const double scale = 1e6 / t.n;
        std::printf("width=%u n=%u mean_us encode=%.3f commit_wait=%.3f gpu=%.3f readback=%.3f\n",
                    width, t.n, t.encode * scale, t.wait * scale, t.gpu * scale, t.read * scale);
    }
    std::printf("cases=%zu mismatches count_or_status=%zu union=%zu rank_slot=%zu fp32_bits=%zu\n",
                fixtures.size(), diff.status, diff.ids, diff.slots, diff.weights);
    if (!diff.ok()) {
        // Fixtures with equal logits need no accurate exp. Differences there
        // point at selection, ordering or the union instead of device math.
        for (const auto &f : diff.fixtures) std::printf("differs fixture=%s words=%zu\n", f.first.c_str(), f.second);
        std::cerr << "GPU routing parity failed. Keep CPU selection.\n";
        return 1;
    }
#else
    (void)argc;
    (void)argv;
    // Cover both signs of the smaller operand, including cancellation and
    // the half-ulp boundary when the exponent gap reaches 24.
    std::vector<uint32_t> table(routing_exp::words);
    REQUIRE(routing_exp::build(table.data()));
    for (int gap = 0; gap <= 26; ++gap) {
        for (int a = 128; a < 256; ++a) {
            for (int b = 128; b < 256; ++b) {
                for (int sign : {-1, 1}) {
                    const float delta = std::abs(a + std::ldexp(float(sign * b), -gap));
                    for (int power : {-35, -32, -23, -8, -2}) {
                        const float d = std::ldexp(delta, power);
                        if (d > 80.0f) continue;
                        const auto bits = f32_bits(d);
                        uint32_t result = f32_bits(1.0f);
                        if (bits >= routing_exp::first) {
                            const auto tail = table[bits % routing_exp::grid];
                            REQUIRE(tail < routing_exp::tails);
                            const auto page = (bits - routing_exp::first) / routing_exp::grid;
                            result = table.at(routing_exp::grid + page * routing_exp::tails + tail);
                        }
                        REQUIRE(result == f32_bits(std::exp(-d)));
                    }
                }
            }
        }
    }
    for (const auto &test : fixtures) {
        auto packet = reference(test);
        if (test.name == "disjoint") REQUIRE(packet[0] == test.shape.pairs());
        if (test.name == "overlap") REQUIRE(packet[0] == (test.shape.columns + 1) * test.shape.k / 2);
        if (test.name == "revisit") REQUIRE(packet[0] == 2 && packet[1] == 17 && packet[2] == 8 && packet[8] == 0);
    }
    std::cout << "CPU routing cases=" << fixtures.size() << " packet mutations=5\n";
#endif
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Qwen4 GPU routing test failed: " << e.what() << '\n';
    return 2;
}
