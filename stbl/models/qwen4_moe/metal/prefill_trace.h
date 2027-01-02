#pragma once

// The normal library has no timer, thread-local lookup or branch for these observations.
#ifndef STBL_METAL_PREFILL_TRACE
#define STBL_PREFILL_OBSERVE(...)
#else
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "models/qwen4_moe/metal/decoder.h"

namespace stbl::models::qwen4_moe::metal {

// The MTP decoder submits on the same thread as the parent. Observe both until
// stbl_prefill returns, leaving pending work charged to the next API call.
struct PrefillTrace {
    using Clock = std::chrono::steady_clock;
    using Batch = stbl::metal::compute::CommandBatch;
    struct Stage {
        uint64_t count = 0;
        double us = 0;
    };
    static inline thread_local PrefillTrace *active = nullptr;

    explicit PrefillTrace(int n) : positions(n) {
        const char *path = std::getenv("STBL_METAL_PREFILL_TRACE_FILE");
        if (!path || !*path) throw std::runtime_error("trace build needs STBL_METAL_PREFILL_TRACE_FILE");
        file.open(path, std::ios::app);
        if (!file) throw std::runtime_error("cannot open prefill trace");
        file.precision(12);
        active = this;
    }
    ~PrefillTrace() { active = nullptr; }

    void account(const DecodeTokenReport &r) {
        row_wait += r.row_wait_us;
        slot_wait += r.read_wait_us;
        lookup += r.lookup_us;
        selection += r.select_us;
        scan += r.head_us;
        spans += r.prefill_spans;
        retries += r.rebuilt_batches;
    }

    void routes(uint32_t layer, const RouteSelection *rows, uint32_t count, uint32_t experts) {
        const auto offset = size_t{layer} * experts;
        if (by_expert.size() < offset + experts) by_expert.resize(offset + experts);
        std::vector<uint32_t> jobs(experts);
        for (uint32_t j = 0; j < count; ++j)
            for (uint32_t rank = 0; rank < rows[j].top_k; ++rank)
                ++jobs.at(rows[j].expert_ids[rank]);
        for (uint32_t i = 0; i < experts; ++i) {
            if (jobs[i]) ++groups[jobs[i]];
            by_expert[offset + i] += jobs[i];
        }
    }

    // Mark boundaries in the encoder without changing command buffers. Drop
    // the previous dispatch counts if a binding forces a rebuild.
    void begin() {
        stages.clear();
        first = 0;
        stage = mtp ? "mtp" : "fold";
        start = Clock::now();
    }
    void mark(const Batch &batch, const char *next) {
        // Host work before a stage's first dispatch, such as a lease check, belongs
        // to that stage. submitted() drops a stage without dispatches and its time.
        if (const uint32_t count = batch.dispatches() - first) {
            const auto now = Clock::now();
            auto &s = stages[stage];
            s.us += std::chrono::duration<double, std::micro>(now - start).count();
            s.count += count;
            first += count;
            start = now;
        }
        if (!mtp) stage = next;
    }
    // Call committed() right after the commit and completed() after the wait. Other batches may be
    // encoded, committed and completed in between. `batch` only tells them apart.
    void committed(const Batch &batch, double encode) {
        waiting[&batch] = {std::move(stages), encode, commit_start, Clock::now()};
        stages.clear();
    }
    // `gpu` is the time on the device and `end` the time from the commit to its end.
    void completed(const Batch &batch, uint32_t dispatches, double gpu, double end) {
        const auto us = [](Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); };
        const auto now = Clock::now();
        const auto found = waiting.find(&batch);
        if (found == waiting.end()) return;  // committed before this call
        const auto sent = std::move(found->second);
        waiting.erase(found);
        const char *kind = nullptr;
        std::string names;
        for (const auto &[key, s] : sent.stages) {
            if (!s.count) continue;
            kind = kind ? "mixed" : key.c_str();
            names += (names.empty() ? "" : "+") + key;
            totals[key].count += s.count;
            totals[key].us += s.us;
        }
        // The times of the device on the clock of the call show where it had nothing to do.
        const double to = us(sent.commit_start - origin) + end;
        file << "{\"kind\":\"" << (kind ? kind : "empty") << "\",\"stages\":\"" << names << "\",\"dispatches\":" << dispatches
             << ",\"gpu_us\":" << gpu << ",\"encode_us\":" << sent.encode << ",\"commit_us\":" << us(sent.commit_end - sent.commit_start)
             << ",\"wait_us\":" << us(now - wait_start) << ",\"gpu_from_us\":" << to - gpu << ",\"gpu_to_us\":" << to
             << ",\"done_us\":" << us(now - origin) << "}\n";
    }
    void finish(uint32_t readers) {
        file << "{\"call_us\":" << std::chrono::duration<double, std::micro>(Clock::now() - origin).count() << ",\"positions\":" << positions << ",\"spans\":" << spans << ",\"tiles\":" << tiles
             << ",\"readers\":" << readers << ",\"copies_bytes\":" << copies << ",\"retries\":" << retries
             << ",\"routed_batches\":" << routed_batches
             << ",\"ahead_leases\":" << ahead_leases << ",\"deferred_leases\":" << deferred_leases
             << ",\"row_wait_us\":" << row_wait << ",\"slot_wait_us\":" << slot_wait
             << ",\"lookup_us\":" << lookup << ",\"route_us\":" << selection - qsa
             << ",\"qsa_select_us\":" << qsa << ",\"head_scan_us\":" << scan
             << ",\"mtp_flush_us\":" << flush << ",\"mtp_positions\":" << flushed << ",\"jobs_per_expert\":{";
        bool comma = false;
        for (const auto &[size, count] : groups) {
            file << (comma ? ",\"" : "\"") << size << "\":" << count;
            comma = true;
        }
        file << "},\"jobs_by_layer_expert\":[";
        for (size_t i = 0; i < by_expert.size(); ++i) file << (i ? "," : "") << by_expert[i];
        file << "],\"stages\":{";
        comma = false;
        for (const auto &[key, s] : totals) {
            file << (comma ? ",\"" : "\"") << key << "\":{\"dispatches\":" << s.count
                 << ",\"encode_us\":" << s.us << "}";
            comma = true;
        }
        file << "}}\n";
        file.close();
        if (!file) throw std::runtime_error("incomplete prefill trace");
    }

    std::ofstream file;
    int positions;
    bool mtp = false;
    uint64_t copies = 0, tiles = 0, spans = 0, retries = 0, flushed = 0, routed_batches = 0;
    uint64_t ahead_leases = 0, deferred_leases = 0;
    double row_wait = 0, slot_wait = 0, lookup = 0, selection = 0, scan = 0, qsa = 0, flush = 0;
    std::map<uint32_t, uint64_t> groups;
    std::vector<uint64_t> by_expert;
    std::map<std::string, Stage> stages, totals;
    struct Sent {
        std::map<std::string, Stage> stages;
        double encode = 0;
        Clock::time_point commit_start, commit_end;
    };
    std::map<const Batch *, Sent> waiting;
    Clock::time_point origin = Clock::now(), start, commit_start, wait_start;
    uint32_t first = 0;
    const char *stage = nullptr;
};

}  // namespace stbl::models::qwen4_moe::metal

#define STBL_PREFILL_OBSERVE(...) do { if (auto *trace = PrefillTrace::active) { __VA_ARGS__; } } while (false)
#endif
