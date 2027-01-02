// Checks how the prefill trace divides one submission among its stages. Needs no Metal device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen4_moe/metal/prefill_trace.h"

namespace stbl::metal::compute {

// The trace asks a batch only for its number of dispatches.
struct CommandBatch::Impl {};
static uint32_t encoded = 0;
CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
uint32_t CommandBatch::dispatches() const { return encoded; }

}  // namespace stbl::metal::compute

using stbl::metal::compute::CommandBatch;
using stbl::metal::compute::encoded;
using stbl::models::qwen4_moe::metal::PrefillTrace;

static void expect(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

// Long enough to stand out from the clock calls around it.
static void host_work() { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }

static void run(const std::string &path) {
    CommandBatch batch;
    PrefillTrace trace(16);
    const auto begin = [&] { encoded = 0, trace.begin(); };
    const auto submit = [&] {
        trace.mark(batch, "end");
        trace.commit_start = trace.wait_start = PrefillTrace::Clock::now();
        trace.committed(batch, 0);
        trace.completed(batch, encoded, 0, 0);
    };

    // A layer submission revalidates its lease before it encodes the first projection.
    begin();
    host_work();
    trace.mark(batch, "routed");
    encoded += 3;
    submit();
    expect(trace.totals.at("routed").count == 3 && !trace.totals.count("fold"), "wrong stage of a leased submission");
    expect(trace.totals.at("routed").us >= 5000, "the work before the first dispatch has no stage");

    // The fold of the previous tile has no mark of its own.
    begin();
    host_work();
    encoded += 1;
    trace.mark(batch, "entry");
    encoded += 2;
    submit();
    expect(trace.totals.at("fold").count == 1 && trace.totals.at("fold").us >= 5000, "wrong fold");
    expect(trace.totals.at("entry").count == 2 && trace.totals.at("entry").us < 5000, "wrong entry");

    // A lost binding encodes the batch again. Only the second attempt runs.
    begin();
    trace.mark(batch, "head");
    encoded += 7;
    begin();
    trace.mark(batch, "head");
    encoded += 4;
    submit();
    expect(trace.totals.at("head").count == 4, "a dropped attempt was counted");

    // The draft head uses the main decoder's encoders.
    trace.mtp = true;
    begin();
    host_work();
    trace.mark(batch, "qsa");
    encoded += 5;
    submit();
    trace.mtp = false;
    expect(trace.totals.at("mtp").count == 5 && trace.totals.at("mtp").us >= 5000 && !trace.totals.count("qsa"),
           "a draft submission was charged to the main decoder");

    // Two batches in flight keep their own stages, and the device times share one clock.
    CommandBatch other;
    begin();
    trace.mark(batch, "routed");
    encoded += 2;
    trace.mark(batch, "end");
    trace.commit_start = PrefillTrace::Clock::now();
    trace.committed(batch, 0);
    begin();
    trace.mark(other, "reduce");
    encoded += 9;
    trace.mark(other, "end");
    trace.commit_start = PrefillTrace::Clock::now();
    trace.committed(other, 0);
    trace.completed(batch, 2, 0, 0);
    trace.completed(other, 9, 0, 0);
    expect(trace.totals.at("routed").count == 5 && trace.totals.at("reduce").count == 9 && trace.waiting.empty(),
           "batches in flight shared their stages");
    trace.finish(8);

    std::ifstream file(path);
    std::vector<std::string> kinds;
    for (std::string line; std::getline(file, line);) kinds.push_back(line.substr(0, line.find(line[2] == 'c' ? ':' : ',')));
    expect(kinds == std::vector<std::string>{"{\"kind\":\"routed\"", "{\"kind\":\"mixed\"", "{\"kind\":\"head\"",
                                             "{\"kind\":\"mtp\"", "{\"kind\":\"routed\"", "{\"kind\":\"reduce\"", "{\"call_us\""},
           "wrong labels");
}

int main(int argc, char **argv) try {
    expect(argc == 2, "usage: test_prefill_trace FILE");
    std::remove(argv[1]);
    setenv("STBL_METAL_PREFILL_TRACE_FILE", argv[1], 1);
    run(argv[1]);
    expect(!PrefillTrace::active, "a finished trace still observes");
    std::cout << "PASS prefill trace\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
