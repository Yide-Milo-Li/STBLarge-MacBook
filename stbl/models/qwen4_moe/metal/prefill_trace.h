#pragma once

// The normal library has no timer, thread-local lookup or branch for these observations.
#ifndef STBL_METAL_PREFILL_TRACE
#define STBL_PREFILL_OBSERVE(...)
#else
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>

#include "models/qwen4_moe/metal/decoder.h"
#include "models/qwen4_moe/metal/prefill_batch.h"

namespace stbl::models::qwen4_moe::metal {

// The MTP decoder submits on the same thread as the parent. Observe both until
// stbl_prefill returns, leaving pending work charged to the next API call.
struct PrefillTrace {
    using Clock = std::chrono::steady_clock;
    using Batch = stbl::metal::compute::CommandBatch;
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

    // The first prepare_fold may flush work retained by a previous API call.
    // Keep its own range until the first new span (or chunk) begins.
    void prepare(const Qwen4Decoder &decoder, uint32_t pending, bool columns, bool drafts,
                 uint32_t capacity = 0, uint32_t reduction = 0) {
        if (model) return;
        model = &decoder.shape();
        std::random_device random;
        call_id = std::to_string((uint64_t{random()} << 32) | random());
        origin = decoder.position();
        context = decoder.config().context;
        prefix = pending;
        prefix_fold = columns ? pending : 0;
        with_mtp = drafts;
        span_capacity = capacity;
        reduce_rows = reduction;
        span(origin - pending, pending);
        work("fold", span_start, pending);
    }
    void span(uint64_t base, uint32_t n) {
        span_start = base;
        span_rows = n;
    }
    void work(const char *role, uint64_t base, uint32_t n, int layer = -1,
              bool parallel = false, uint32_t fold = 0) {
        current = {role, base, n, layer, parallel, fold};
    }
    void selected(double us) {
        qsa += us;
        pending_selection = us;
    }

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
    void begin(uint32_t attempt = 0, uint8_t part = 0, uint64_t position = 0, uint32_t columns = 0) {
        stages.clear();
        pending_jobs = pending_runs = 0;
        retry = attempt;
        split_part = part;
        routed_layer = -1;
        // MTP encodes the anchor one position before the true successor.
        // The surrounding main tile must survive a nested flush.
        batch_work = mtp ? Work{"mtp", position, columns ? columns : 1, 0, false, 0} : current;
        if (part == 2) batch_work.fold = 0;
        first = 0;
        stage = mtp ? "mtp" : "fold";
        start = Clock::now();
    }
    // Slot numbers are local to one lease. A full batch can also cut a
    // single expert in two. Neither boundary can be crossed by a projection.
    void expert_runs(const std::vector<PrefillJob> &jobs, size_t count, uint32_t top_k, size_t layers) {
        if (mtp || pending_jobs || !top_k || top_k > kMaxRoutedExperts || !layers ||
            !count || count > jobs.size() || count > kForwardWidth * top_k)
            throw std::runtime_error("invalid routed trace batch");
        for (size_t j = 0; j < count; ++j) {
            if (jobs[j].pair.rank >= top_k) throw std::runtime_error("invalid routed trace rank");
            job_positions[j] = span_start + jobs[j].pair.column;
            if (!j || jobs[j].slot != jobs[j - 1].slot) runs[pending_runs++] = 0;
            ++runs[pending_runs - 1];
        }
        pending_jobs = count;
        run_top_k = top_k;
        run_layers = layers;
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
    void submitted(uint32_t dispatches, double gpu, double encode) {
        const double wait = std::chrono::duration<double, std::micro>(Clock::now() - wait_start).count();
        const double commit = std::chrono::duration<double, std::micro>(wait_start - commit_start).count();
        const char *kind = nullptr;
        for (const auto &[key, s] : stages) {
            if (!s.count) continue;
            kind = kind ? "mixed" : key.c_str();
            totals[key].count += s.count;
            totals[key].us += s.us;
        }
        file << "{\"kind\":\"" << (kind ? kind : "empty") << "\",\"dispatches\":" << dispatches
             << ",\"gpu_us\":" << gpu << ",\"encode_us\":" << encode << ",\"commit_us\":" << commit
             << ",\"wait_us\":" << wait;
        // Only completed submissions reach here. begin() discards a stale
        // binding attempt before the decoder rebuilds either projection.
        if (pending_jobs) {
            file << ",\"expert_jobs\":" << pending_jobs << ",\"expert_runs\":[";
            for (size_t i = 0; i < pending_runs; ++i) file << (i ? "," : "") << runs[i];
            file << ']';
            run_jobs += pending_jobs;
            run_count += pending_runs;
            ++run_batches;
        }
        if (model) write_work();
        pending_selection = 0;
        file << "}\n";
    }
    void write_work() {
        const auto &w = batch_work;
        const char *type = w.layer < 0 ? "none" : (mtp || model->qsa.at(w.layer) ? "qsa" : "gdn");
        file << ",\"call_id\":\"" << call_id << "\",\"seq\":" << submissions++
             << ",\"span_start\":" << span_start << ",\"span_rows\":" << span_rows
             << ",\"phase\":\"" << w.phase << "\",\"first\":" << w.first << ",\"rows\":" << w.rows
             << ",\"layer\":" << w.layer << ",\"layer_type\":\"" << type << "\",\"routed_layer\":" << routed_layer
             << ",\"fold_rows\":" << w.fold << ",\"parallel\":" << w.parallel << ",\"part\":" << split_part
             << ",\"retry\":" << retry << ",\"qsa_select_us\":" << pending_selection << ",\"stage_dispatches\":{";
        bool comma = false;
        for (const auto &[name, s] : stages) {
            file << (comma ? ",\"" : "\"") << name << "\":" << s.count;
            comma = true;
        }
        file << '}';
        // An expert batch can gather nonadjacent positions across many tiles.
        if (pending_jobs) {
            file << ",\"job_positions\":[";
            for (size_t i = 0; i < pending_jobs; ++i) file << (i ? "," : "") << job_positions[i];
            file << ']';
        }
    }
    void finish(uint32_t readers) {
        if (spans) {
            uint64_t routed = 0;
            for (auto n : by_expert) routed += n;
            if (!run_jobs || run_jobs != routed || run_batches != routed_batches ||
                run_jobs != uint64_t(positions) * run_top_k * run_layers)
                throw std::runtime_error("incomplete routed trace");
        }
        file << "{\"positions\":" << positions << ",\"spans\":" << spans << ",\"tiles\":" << tiles
             << ",\"readers\":" << readers << ",\"copies_bytes\":" << copies << ",\"retries\":" << retries
             << ",\"direct_span_tiles\":" << direct_span_tiles
             << ",\"batch_lookup_layers\":" << batch_lookup_layers
             << ",\"fast_plan_layers\":" << fast_plan_layers
             << ",\"routed_batches\":" << routed_batches;
        if (model) {
            file << ",\"attribution\":{\"version\":1,\"call_id\":\"" << call_id << "\",\"count\":" << submissions
                 << ",\"start\":" << origin << ",\"context\":" << context << ",\"pending\":" << prefix
                 << ",\"pending_fold\":" << prefix_fold << ",\"mtp\":" << with_mtp
                 << ",\"span_capacity\":" << span_capacity << ",\"reduce_rows\":" << reduce_rows
                 << ",\"top_k\":" << model->top_k << ",\"experts\":" << model->experts
                 << ",\"index_budget\":" << model->index_budget << ",\"ple_layer\":" << model->ple_layer
                 << ",\"layer_types\":\"";
            for (bool is_qsa : model->qsa) file << (is_qsa ? 'Q' : 'G');
            file << "\"}";
        }
        if (spans) file << ",\"expert_run_count\":" << run_count << ",\"expert_run_jobs\":" << run_jobs
                        << ",\"expert_top_k\":" << run_top_k << ",\"expert_layers\":" << run_layers;
        file << ",\"ahead_leases\":" << ahead_leases << ",\"deferred_leases\":" << deferred_leases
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
    struct Work {
        const char *phase;
        uint64_t first;
        uint32_t rows;
        int layer;
        bool parallel;
        uint32_t fold;
    };
    Work current{}, batch_work{};
    const ModelShape *model = nullptr;
    std::string call_id;
    uint64_t origin = 0, context = 0, span_start = 0, submissions = 0;
    uint64_t job_positions[kForwardWidth * kMaxRoutedExperts]{};
    uint32_t prefix = 0, prefix_fold = 0, span_capacity = 0, reduce_rows = 0, span_rows = 0, retry = 0, split_part = 0;
    int routed_layer = -1;
    bool with_mtp = false;
    double pending_selection = 0;
    int positions;
    bool mtp = false;
    uint64_t copies = 0, tiles = 0, spans = 0, retries = 0, flushed = 0, routed_batches = 0;
    uint64_t ahead_leases = 0, deferred_leases = 0, direct_span_tiles = 0;
    uint64_t batch_lookup_layers = 0, fast_plan_layers = 0;
    uint32_t runs[kForwardWidth * kMaxRoutedExperts]{}, run_top_k = 0;
    size_t pending_jobs = 0, pending_runs = 0, run_layers = 0;
    uint64_t run_jobs = 0, run_count = 0, run_batches = 0;
    double row_wait = 0, slot_wait = 0, lookup = 0, selection = 0, scan = 0, qsa = 0, flush = 0;
    std::map<uint32_t, uint64_t> groups;
    std::vector<uint64_t> by_expert;
    struct Stage {
        uint64_t count = 0;
        double us = 0;
    };
    std::map<std::string, Stage> stages, totals;
    Clock::time_point start, commit_start, wait_start;
    uint32_t first = 0;
    const char *stage = nullptr;
};

}  // namespace stbl::models::qwen4_moe::metal

#define STBL_PREFILL_OBSERVE(...) do { if (auto *trace = PrefillTrace::active) { __VA_ARGS__; } } while (false)
#endif
