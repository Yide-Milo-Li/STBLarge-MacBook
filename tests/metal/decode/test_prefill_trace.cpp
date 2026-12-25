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
        trace.submitted(encoded, 0, 0);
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
    trace.finish(8);

    std::ifstream file(path);
    std::vector<std::string> kinds;
    for (std::string line; std::getline(file, line);) kinds.push_back(line.substr(0, line.find(',')));
    expect(kinds == std::vector<std::string>{"{\"kind\":\"routed\"", "{\"kind\":\"mixed\"", "{\"kind\":\"head\"",
                                             "{\"kind\":\"mtp\"", "{\"positions\":16"}, "wrong labels");
}

// The owner of a submission is set before the encoder runs, and a flush or a rebuild can come in between.
static void attribution(const std::string &path) {
    stbl::models::qwen4_moe::metal::ModelShape shape;
    shape.qsa = {false, true};
    CommandBatch batch;
    PrefillTrace trace(16);
    trace.model = &shape;
    trace.call_id = "7";
    const auto submit = [&](uint32_t attempt, uint8_t part, uint64_t position, uint32_t columns, const char *stage) {
        encoded = 0;
        trace.begin(attempt, part, position, columns);
        trace.mark(batch, stage);
        encoded = 2;
        trace.mark(batch, "end");
        trace.commit_start = trace.wait_start = PrefillTrace::Clock::now();
        trace.submitted(encoded, 0, 0);
    };
    trace.span(40, 16);

    // The front of a split tile keeps the retained rows. The selection between the halves belongs to the back.
    trace.work("dense", 48, 8, 1, false, 3);
    submit(0, 1, 48, 8, "qsa");
    trace.selected(2.5);
    submit(0, 2, 48, 8, "qsa");

    // A flush between two submissions has its own anchors. It must not replace the owner of the next one.
    trace.mtp = true;
    submit(0, 0, 47, 0, "mtp");
    trace.mtp = false;
    submit(0, 0, 48, 8, "qsa");

    // A rebuild starts over, including the layer whose experts it runs.
    trace.work("head", 48, 8);
    trace.begin(0, 0, 48, 8);
    trace.routed_layer = 1;
    submit(1, 0, 48, 8, "head");

    std::ifstream file(path);
    trace.file.flush();
    const std::string head = "\"call_id\":\"7\",\"seq\":", span = ",\"span_start\":40,\"span_rows\":16,\"phase\":";
    const std::string expected[] = {
        "0" + span + "\"dense\",\"first\":48,\"rows\":8,\"layer\":1,\"layer_type\":\"qsa\",\"routed_layer\":-1,"
            "\"fold_rows\":3,\"parallel\":0,\"part\":1,\"retry\":0,\"qsa_select_us\":0,",
        "1" + span + "\"dense\",\"first\":48,\"rows\":8,\"layer\":1,\"layer_type\":\"qsa\",\"routed_layer\":-1,"
            "\"fold_rows\":0,\"parallel\":0,\"part\":2,\"retry\":0,\"qsa_select_us\":2.5,",
        "2" + span + "\"mtp\",\"first\":47,\"rows\":1,\"layer\":0,\"layer_type\":\"qsa\",\"routed_layer\":-1,"
            "\"fold_rows\":0,\"parallel\":0,\"part\":0,\"retry\":0,\"qsa_select_us\":0,",
        "3" + span + "\"dense\",\"first\":48,\"rows\":8,\"layer\":1,\"layer_type\":\"qsa\",\"routed_layer\":-1,"
            "\"fold_rows\":3,\"parallel\":0,\"part\":0,\"retry\":0,\"qsa_select_us\":0,",
        "4" + span + "\"head\",\"first\":48,\"rows\":8,\"layer\":-1,\"layer_type\":\"none\",\"routed_layer\":-1,"
            "\"fold_rows\":0,\"parallel\":0,\"part\":0,\"retry\":1,\"qsa_select_us\":0,",
    };
    for (const auto &fields : expected) {
        std::string line;
        expect(bool(std::getline(file, line)) && line.find(head + fields) != std::string::npos, "expected " + fields + " in " + line);
    }
}

int main(int argc, char **argv) try {
    expect(argc == 2, "usage: test_prefill_trace FILE");
    std::remove(argv[1]);
    setenv("STBL_METAL_PREFILL_TRACE_FILE", argv[1], 1);
    run(argv[1]);
    std::remove(argv[1]);
    attribution(argv[1]);
    expect(!PrefillTrace::active, "a finished trace still observes");
    std::cout << "PASS prefill trace\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
