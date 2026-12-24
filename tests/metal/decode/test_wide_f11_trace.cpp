// Feed the same lease-local slot numbers twice. Each lease has four
// experts with 65 positions each and crosses four full batch boundaries.
#include <iostream>

#include "models/qwen4_moe/metal/prefill_trace.h"
#include "models/qwen4_moe/metal/wide_f11/wide_f11_replay.h"

using namespace stbl::models::qwen4_moe::metal;

static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void capture(bool wrong_total) {
    PrefillTrace trace(65);
    std::vector<RouteSelection> rows(65);
    for (auto &row : rows) {
        row.top_k = 8;
        for (uint32_t i = 0; i < 8; ++i) row.expert_ids[i] = i;
    }
    trace.routes(0, rows.data(), rows.size(), 8);
    trace.spans = 1;
    std::vector<PrefillJob> jobs(64);
    for (size_t count : {0, 1, 65}) {
        trace.begin();
        jobs[0].pair.rank = count == 1 ? 8 : 0;
        bool refused = false;
        try { trace.expert_runs(jobs, count, 8, 1); }
        catch (const std::runtime_error &) { refused = true; }
        require(refused, "invalid job count or rank was accepted");
    }
    trace.begin();
    trace.expert_runs(jobs, 17, 8, 1);
    require(!trace.run_jobs && !trace.run_count, "charged an unsubmitted encode");
    for (uint32_t lease = 0; lease < 2; ++lease) {
        for (uint32_t first = 0; first < 260; first += 64) {
            const auto count = std::min(64u, 260 - first);
            for (uint32_t i = 0; i < count; ++i) {
                const auto slot = (first + i) / 65;
                jobs[i].slot = slot;
                jobs[i].pair = {(first + i) % 65, 4 * lease + slot};
            }
            trace.begin();
            trace.expert_runs(jobs, count, 8, 1);
            if (!first) {
                ++trace.retries;
                trace.begin();
                trace.expert_runs(jobs, count, 8, 1);
            }
            trace.stages["routed"].count = 2 * count;
            trace.stages["batch_swiglu"].count = 1;
            trace.commit_start = trace.wait_start = PrefillTrace::Clock::now();
            trace.submitted(2 * count + 1, 0, 0);
            ++trace.routed_batches;
        }
    }
    require(trace.run_count == 16 && trace.run_jobs == 520 && trace.run_batches == 10, "retry or flush miscount");
    if (wrong_total) --trace.routed_batches;
    trace.finish(8);
}

static void plans() {
    const replay::Costs priced{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 25};
    const auto all = replay::select(priced);
    require(all[8].pieces[0].width == 0 && all[9].pieces[0].width == 0, "sparse group or tie changed");
    require(all[16].pieces[0].width == 16 && all[32].pieces[0].width == 32 && all[64].pieces[0].width == 64,
            "wrong full tile");
    require(all[33].size == 2 && all[33].pieces[0].width == 32 && all[33].pieces[1].width == 0 &&
            all[33].pieces[1].jobs == 1 && all[33].cost == 16, "priced scalar tail");
    auto partial = priced;
    partial[9] = partial[10] = 0;
    const auto limited = replay::select(partial);
    require(limited[64].size == 4 && limited[64].cost == 36 && limited[63].pieces[3].jobs == 15,
            "repeated narrow tiles or partial tail");
    partial[0] = 0;
    for (auto costs : {replay::Costs{}, partial}) {
        const auto fallback = replay::select(costs);
        for (uint32_t n = 1; n <= 64; ++n)
            require(fallback[n].size == 1 && !fallback[n].pieces[0].width && fallback[n].pieces[0].jobs == n &&
                    fallback[n].dispatches() == (n + 7) / 8, "unqualified fallback");
    }
}

int main(int argc, char **argv) try {
    require(argc == 2, "expected output path");
    plans();
    setenv("STBL_METAL_PREFILL_TRACE_FILE", "/dev/null", 1);
    bool refused = false;
    try { capture(true); }
    catch (const std::runtime_error &e) {
        if (std::string(e.what()) != "incomplete routed trace") throw;
        refused = true;
    }
    require(refused, "wrong batch total was accepted");
    setenv("STBL_METAL_PREFILL_TRACE_FILE", argv[1], 1);
    capture(false);
    std::cout << "PASS submission capture, retries, totals and tile costs\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
