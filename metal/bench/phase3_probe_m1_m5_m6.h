#pragma once

// Measurements 1 (bind vs CRC32C, solo and Gate C GPU overlap),
// 5 (real-slot pread QD sweep, first-touch vs already-touched),
// and 6 (10-minute 6,857-slot residency loop).

#include "phase3_probe_common.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "core/crc32c.h"
#include "core/f11_format.h"
#include "metal/compute/validate.h"

namespace stbl::metal::phase3 {

constexpr uint64_t kSlotBytes = 4374528ull;
constexpr uint64_t kGateUpPackedBytes = 2899968ull;
constexpr uint64_t kDownPackedBytes = 1474560ull;
constexpr uint64_t kSlotCodes = 3145728ull;
constexpr int32_t kGateUpRows = 1024;
constexpr int32_t kGateUpK = 2048;
constexpr int32_t kDownRows = 2048;
constexpr int32_t kDownK = 512;
constexpr uint64_t kCacheCapacitySlots = 6857ull;
constexpr uint64_t kCacheCapacityBytes = kCacheCapacitySlots * kSlotBytes;  // 29,996,138,496 B

struct LoadedSlotMeta {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint64_t offset_bytes = 0;
    uint64_t gu_exc_base = 0;
    uint64_t gu_exc_len = 0;
    uint32_t gu_crc_block = 0;
    uint64_t dn_exc_base = 0;
    uint64_t dn_exc_len = 0;
    uint32_t dn_crc_block = 0;
};

inline bool fill_slot_meta(const stbl::metal::weights::WeightStore &store,
                           uint32_t layer,
                           uint32_t expert,
                           uint64_t buf_offset,
                           LoadedSlotMeta &out,
                           std::string &err_out) {
    using namespace stbl::metal::weights;
    ExpertDescriptor desc;
    Error werr;
    if (!store.locate_expert(ExpertGroup::kMain, layer, expert, desc, werr)) {
        err_out = werr.format();
        return false;
    }
    stbl::metal::compute::ComputeError cerr;
    if (!stbl::metal::compute::validate_expert_slot_partition(desc, kSlotBytes, cerr)) {
        err_out = cerr.format();
        return false;
    }
    const auto &p0 = desc.projections[0];
    const auto &p1 = desc.projections[1];
    if (p0.rows != kGateUpRows || p0.k != kGateUpK || p0.packed_bytes != kGateUpPackedBytes ||
        p1.rows != kDownRows || p1.k != kDownK || p1.packed_bytes != kDownPackedBytes) {
        err_out = "unexpected expert block dimensions";
        return false;
    }
    out.layer = layer;
    out.expert = expert;
    out.offset_bytes = buf_offset;
    out.gu_exc_base = p0.exception_range.offset;
    out.gu_exc_len = p0.exception_range.length;
    out.gu_crc_block = p0.crc_block;
    out.dn_exc_base = p1.exception_range.offset;
    out.dn_exc_len = p1.exception_range.length;
    out.dn_crc_block = p1.crc_block;
    return true;
}

// Persistent worker pool for executing uniform range tasks across nt threads without respawn overhead.
class RangeThreadPool {
public:
    explicit RangeThreadPool(int nt) : nt_(nt) {
        threads_.reserve(nt_);
        for (int t = 0; t < nt_; ++t) {
            threads_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~RangeThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_all();
        for (auto &th : threads_) th.join();
    }

    template <typename Fn>
    void run(Fn &&fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = [&](int tid) { fn(tid, nt_); };
            done_ = 0;
            ++gen_;
        }
        cv_go_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_ == nt_; });
    }

private:
    void worker_loop(int tid) {
        uint64_t last_gen = 0;
        for (;;) {
            std::function<void(int)> local_task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != last_gen; });
                if (stop_) return;
                last_gen = gen_;
                local_task = task_;
            }
            local_task(tid);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (++done_ == nt_) cv_done_.notify_one();
            }
        }
    }

    int nt_;
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_go_, cv_done_;
    uint64_t gen_ = 0;
    int done_ = 0;
    bool stop_ = false;
    std::function<void(int)> task_;
};

// -----------------------------------------------------------------------------
// Measurement 5: Reads of real slots (pread F_NOCACHE=1, F_RDAHEAD=0)
// -----------------------------------------------------------------------------

struct M5Result {
    bool passed = false;
    bool contiguous_slot_read = false;
    uint64_t checked_slots = 0;
    VmStatsSnapshot vm_before;
    VmStatsSnapshot vm_after;
    struct QdCell {
        int qd = 0;
        size_t first_touch_n = 0;
        double first_touch_gbps = 0.0;
        double first_touch_slots_per_s = 0.0;
        double first_touch_elapsed_ms = 0.0;
        Stats first_touch_lat_ms;

        size_t touched_passes = 0;
        size_t touched_n = 0;
        double touched_gbps = 0.0;
        double touched_slots_per_s = 0.0;
        double touched_elapsed_ms = 0.0;
        Stats touched_lat_ms;
    };
    std::vector<QdCell> cells;

    std::string json() const {
        std::ostringstream os;
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"slot_bytes\":" << kSlotBytes
           << ",\"contiguous_slot_read\":" << (contiguous_slot_read ? "true" : "false")
           << ",\"checked_slots\":" << checked_slots
           << ",\"ubc_vm_before\":" << vm_stats_json(vm_before)
           << ",\"ubc_vm_after\":" << vm_stats_json(vm_after)
           << ",\"ubc_external_delta_bytes\":"
           << (static_cast<int64_t>(vm_after.external_pages * vm_after.page_size) -
               static_cast<int64_t>(vm_before.external_pages * vm_before.page_size))
           << ",\"cells\":[";
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto &c = cells[i];
            os << (i ? "," : "") << "{\"qd\":" << c.qd
               << ",\"first_touch\":{\"samples\":" << c.first_touch_n
               << ",\"throughput_gbps\":" << json_num(c.first_touch_gbps, 3)
               << ",\"slots_per_s\":" << json_num(c.first_touch_slots_per_s, 1)
               << ",\"elapsed_ms\":" << json_num(c.first_touch_elapsed_ms, 2)
               << ",\"latency_ms\":" << stats_json(c.first_touch_lat_ms, 4) << "}"
               << ",\"already_touched\":{\"passes\":" << c.touched_passes
               << ",\"samples\":" << c.touched_n
               << ",\"throughput_gbps\":" << json_num(c.touched_gbps, 3)
               << ",\"slots_per_s\":" << json_num(c.touched_slots_per_s, 1)
               << ",\"elapsed_ms\":" << json_num(c.touched_elapsed_ms, 2)
               << ",\"latency_ms\":" << stats_json(c.touched_lat_ms, 4) << "}}";
        }
        os << "]}";
        return os.str();
    }
};

inline bool run_measurement_5(const stbl::metal::compute::Dispatcher &disp,
                              const stbl::metal::weights::WeightStore &store,
                              const LayerFds &lfds,
                              M5Result &out,
                              std::string &err_out) {
    using namespace stbl::metal::compute;
    using namespace stbl::metal::weights;
    out = M5Result{};
    fprintf(stderr, "=== Measurement 5: Reads of real slots (F_NOCACHE=1, F_RDAHEAD=0) ===\n");

    // Verify slot contiguity across all 40 main layers x 256 experts = 10,240 slots.
    uint64_t checked = 0;
    for (uint32_t layer = 0; layer < 40; ++layer) {
        for (uint32_t expert = 0; expert < 256; ++expert) {
            ExpertDescriptor desc;
            Error werr;
            ComputeError cerr;
            if (!store.locate_expert(ExpertGroup::kMain, layer, expert, desc, werr)) {
                err_out = "M5 locate_expert failed: " + werr.format();
                return false;
            }
            if (!validate_expert_slot_partition(desc, kSlotBytes, cerr)) {
                err_out = "M5 slot partition failed: " + cerr.format();
                return false;
            }
            ++checked;
        }
    }
    out.contiguous_slot_read = true;
    out.checked_slots = checked;
    out.vm_before = sample_vm_stats();

    struct ReadReq {
        uint32_t layer = 0;
        uint32_t expert = 0;
        off_t file_offset = 0;
        uint64_t dst_offset = 0;
    };

    // Warmup pread path on a small 16-slot buffer (>= 50 ms).
    {
        DeviceBuffer warm_buf;
        ComputeError cerr;
        if (!disp.alloc_shared(16 * kSlotBytes, warm_buf, cerr)) {
            err_out = cerr.format();
            return false;
        }
        uint8_t *dst = static_cast<uint8_t *>(warm_buf.contents());
        const auto t_w = Clock::now();
        int idx = 0;
        while (us_since(t_w) < 60000.0 || idx < 16) {
            const uint32_t layer = static_cast<uint32_t>(idx % 40);
            const uint32_t expert = static_cast<uint32_t>((idx * 17) % 256);
            if (!pread_full(lfds.fds[layer], dst + (idx % 16) * kSlotBytes, kSlotBytes,
                            static_cast<off_t>(expert * kSlotBytes))) {
                err_out = "M5 warmup pread failed";
                return false;
            }
            ++idx;
        }
    }

    // 288 slots = 1.26 GB per pass, divisible by LCM(1, 4, 8, 12, 16) = 48.
    constexpr size_t kSlotsPerPass = 288;
    const int qds[] = {1, 4, 8, 12, 16};
    SplitMix64 rng(0x3141592653589793ULL);

    // Build a shuffled permutation of all 10,240 main slots so consecutive passes touch cold SSD ranges.
    std::vector<uint32_t> perm(10240);
    std::iota(perm.begin(), perm.end(), 0u);
    for (size_t i = perm.size(); i > 1; --i) {
        const size_t j = static_cast<size_t>(rng.next() % i);
        std::swap(perm[i - 1], perm[j]);
    }
    size_t perm_cursor = 0;
    auto next_reqs = [&](size_t count) {
        std::vector<ReadReq> reqs(count);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t id = perm[perm_cursor % perm.size()];
            ++perm_cursor;
            const uint32_t layer = id / 256u;
            const uint32_t expert = id % 256u;
            reqs[i] = {layer, expert, static_cast<off_t>(static_cast<uint64_t>(expert) * kSlotBytes),
                       static_cast<uint64_t>(i) * kSlotBytes};
        }
        return reqs;
    };

    for (int qd : qds) {
        DeviceBuffer buf;
        ComputeError cerr;
        if (!disp.alloc_shared(kSlotsPerPass * kSlotBytes, buf, cerr)) {
            err_out = "M5 alloc_shared failed: " + cerr.format();
            return false;
        }
        uint8_t *dst_base = static_cast<uint8_t *>(buf.contents());
        RangeThreadPool pool(qd);

        auto run_pass = [&](const std::vector<ReadReq> &reqs, std::vector<double> &lat_ms, double &elapsed_ms) -> bool {
            lat_ms.assign(reqs.size(), 0.0);
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> ok{true};
            const auto t0 = Clock::now();
            pool.run([&](int, int) {
                for (;;) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= reqs.size()) break;
                    const auto &r = reqs[i];
                    const auto rt0 = Clock::now();
                    if (!pread_full(lfds.fds[r.layer], dst_base + r.dst_offset, kSlotBytes, r.file_offset)) {
                        ok.store(false, std::memory_order_relaxed);
                        break;
                    }
                    lat_ms[i] = us_since(rt0) * 1e-3;
                }
            });
            elapsed_ms = us_since(t0) * 1e-3;
            return ok.load();
        };

        M5Result::QdCell cell;
        cell.qd = qd;

        // First-touch pass into freshly allocated untouched Metal buffer.
        std::vector<double> ft_lat;
        double ft_ms = 0.0;
        const auto ft_reqs = next_reqs(kSlotsPerPass);
        if (!run_pass(ft_reqs, ft_lat, ft_ms)) {
            err_out = "M5 first-touch pread failed";
            return false;
        }
        cell.first_touch_n = ft_lat.size();
        cell.first_touch_elapsed_ms = ft_ms;
        cell.first_touch_gbps = (static_cast<double>(kSlotsPerPass) * kSlotBytes / 1e9) / (ft_ms * 1e-3);
        cell.first_touch_slots_per_s = static_cast<double>(kSlotsPerPass) / (ft_ms * 1e-3);
        cell.first_touch_lat_ms = compute_stats(ft_lat);

        // Warmup already-touched pass (>= 50 ms).
        std::vector<double> warm_lat;
        double warm_ms = 0.0;
        if (!run_pass(next_reqs(kSlotsPerPass), warm_lat, warm_ms)) {
            err_out = "M5 warmup pread failed";
            return false;
        }

        // Timed already-touched passes (3 passes = 864 reads).
        constexpr size_t kTouchedPasses = 3;
        std::vector<double> all_lat;
        all_lat.reserve(kTouchedPasses * kSlotsPerPass);
        double sum_ms = 0.0;
        for (size_t p = 0; p < kTouchedPasses; ++p) {
            std::vector<double> p_lat;
            double p_ms = 0.0;
            if (!run_pass(next_reqs(kSlotsPerPass), p_lat, p_ms)) {
                err_out = "M5 already-touched pread failed";
                return false;
            }
            sum_ms += p_ms;
            all_lat.insert(all_lat.end(), p_lat.begin(), p_lat.end());
        }
        cell.touched_passes = kTouchedPasses;
        cell.touched_n = all_lat.size();
        cell.touched_elapsed_ms = sum_ms;
        cell.touched_gbps = (static_cast<double>(all_lat.size()) * kSlotBytes / 1e9) / (sum_ms * 1e-3);
        cell.touched_slots_per_s = static_cast<double>(all_lat.size()) / (sum_ms * 1e-3);
        cell.touched_lat_ms = compute_stats(all_lat);

        fprintf(stderr,
                "  QD=%2d | first-touch: %5.2f GB/s (p50 %.3f / p95 %.3f / p99 %.3f ms) | "
                "touched: %5.2f GB/s (p50 %.3f / p95 %.3f / p99 %.3f ms)\n",
                qd, cell.first_touch_gbps, cell.first_touch_lat_ms.p50, cell.first_touch_lat_ms.p95,
                cell.first_touch_lat_ms.p99, cell.touched_gbps, cell.touched_lat_ms.p50,
                cell.touched_lat_ms.p95, cell.touched_lat_ms.p99);
        out.cells.push_back(std::move(cell));
    }

    out.vm_after = sample_vm_stats();
    out.passed = true;
    return true;
}

// -----------------------------------------------------------------------------
// Measurement 1: Bind cost per real slot (bind_f11_k_block vs CRC32C, solo + Gate C)
// -----------------------------------------------------------------------------

struct M1Result {
    bool passed = false;
    size_t binder_slots = 0;
    size_t gpu_pool_slots = 0;
    struct SoloGpu {
        uint64_t dispatches = 0;
        double elapsed_s = 0.0;
        double slots_per_s = 0.0;
        double f11_dram_gbps = 0.0;
        double bf16_equiv_gbps = 0.0;
        Stats batch_wall_us;
        Stats batch_gpu_us;
    } solo_gpu;

    struct Cell {
        std::string method;  // "bind_f11_k_block" or "crc32c"
        int threads = 1;
        bool gpu_contended = false;
        uint64_t passes = 0;
        uint64_t slots_processed = 0;
        double elapsed_s = 0.0;
        double ms_per_slot = 0.0;
        double slots_per_s = 0.0;
        double packed_gbps = 0.0;
        Stats slot_ms;
        // Populated when gpu_contended == true
        uint64_t gpu_dispatches = 0;
        double gpu_slots_per_s = 0.0;
        double gpu_f11_dram_gbps = 0.0;
        double gpu_bf16_equiv_gbps = 0.0;
        double gpu_retention = 0.0;
    };
    std::vector<Cell> cells;

    std::string json() const {
        std::ostringstream os;
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"binder_slots\":" << binder_slots
           << ",\"gpu_pool_slots\":" << gpu_pool_slots
           << ",\"slot_bytes\":" << kSlotBytes
           << ",\"slot_codes\":" << kSlotCodes
           << ",\"reference_drive_gbps\":13.9"
           << ",\"reference_drive_slots_per_s\":3177"
           << ",\"solo_gpu\":{\"dispatches\":" << solo_gpu.dispatches
           << ",\"elapsed_s\":" << json_num(solo_gpu.elapsed_s, 4)
           << ",\"slots_per_s\":" << json_num(solo_gpu.slots_per_s, 1)
           << ",\"f11_dram_gbps\":" << json_num(solo_gpu.f11_dram_gbps, 3)
           << ",\"bf16_equiv_gbps\":" << json_num(solo_gpu.bf16_equiv_gbps, 3)
           << ",\"batch_wall_us\":" << stats_json(solo_gpu.batch_wall_us, 2)
           << ",\"batch_gpu_us\":" << stats_json(solo_gpu.batch_gpu_us, 2) << "}"
           << ",\"cells\":[";
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto &c = cells[i];
            os << (i ? "," : "") << "{\"method\":" << json_escape(c.method)
               << ",\"threads\":" << c.threads
               << ",\"gpu_contended\":" << (c.gpu_contended ? "true" : "false")
               << ",\"passes\":" << c.passes
               << ",\"slots_processed\":" << c.slots_processed
               << ",\"elapsed_s\":" << json_num(c.elapsed_s, 4)
               << ",\"ms_per_slot\":" << json_num(c.ms_per_slot, 5)
               << ",\"slots_per_s\":" << json_num(c.slots_per_s, 2)
               << ",\"packed_gbps\":" << json_num(c.packed_gbps, 3)
               << ",\"slot_ms\":" << stats_json(c.slot_ms, 5);
            if (c.gpu_contended) {
                os << ",\"gpu_dispatches\":" << c.gpu_dispatches
                   << ",\"gpu_slots_per_s\":" << json_num(c.gpu_slots_per_s, 1)
                   << ",\"gpu_f11_dram_gbps\":" << json_num(c.gpu_f11_dram_gbps, 3)
                   << ",\"gpu_bf16_equiv_gbps\":" << json_num(c.gpu_bf16_equiv_gbps, 3)
                   << ",\"gpu_retention\":" << json_num(c.gpu_retention, 4);
            }
            os << "}";
        }
        os << "]}";
        return os.str();
    }
};

inline bool run_measurement_1(const stbl::metal::compute::Dispatcher &disp,
                              const stbl::metal::weights::WeightStore &store,
                              const LayerFds &lfds,
                              M1Result &out,
                              std::string &err_out) {
    using namespace stbl::metal::compute;
    using namespace stbl::metal::weights;
    using namespace stbl::models::qwen4_moe::metal;
    out = M1Result{};
    fprintf(stderr, "=== Measurement 1: Bind cost per real slot (bind vs CRC32C, solo & Gate C) ===\n");

    constexpr size_t kBinderSlots = 128;
    constexpr size_t kGpuPoolSlots = 192;  // 24 eight-way groups
    out.binder_slots = kBinderSlots;
    out.gpu_pool_slots = kGpuPoolSlots;

    DeviceBuffer binder_buf, gpu_pool_buf, exc_buf, x_buf, y_buf;
    ComputeError cerr;
    const uint64_t exc_total = store.catalog().expert_store.esc_total;
    if (!disp.alloc_shared(kBinderSlots * kSlotBytes, binder_buf, cerr) ||
        !disp.alloc_shared(kGpuPoolSlots * kGateUpPackedBytes, gpu_pool_buf, cerr) ||
        !disp.alloc_shared(exc_total + f11::kSlack, exc_buf, cerr) ||
        !disp.alloc_shared(static_cast<uint64_t>(kGateUpK) * 2ull, x_buf, cerr) ||
        !disp.alloc_shared(2ull * 64ull * static_cast<uint64_t>(kGateUpRows) * 2ull, y_buf, cerr)) {
        err_out = "M1 alloc_shared failed: " + cerr.format();
        return false;
    }

    // Load global exception list + 8 zero slack bytes.
    {
        ExpertDescriptor d0;
        Error werr;
        if (!store.locate_expert(ExpertGroup::kMain, 0, 0, d0, werr) ||
            !store.read_into({d0.combined_exception_range.file_id, 0, exc_total},
                             static_cast<uint8_t *>(exc_buf.contents()), exc_total, werr)) {
            err_out = "M1 read exc.bin failed: " + werr.format();
            return false;
        }
        memset(static_cast<uint8_t *>(exc_buf.contents()) + exc_total, 0, f11::kSlack);
    }

    // Load 128 distinct real slots across all 40 layers (experts in 0..191) via F_NOCACHE pread.
    std::vector<LoadedSlotMeta> binder_meta(kBinderSlots);
    uint8_t *binder_ptr = static_cast<uint8_t *>(binder_buf.contents());
    for (size_t i = 0; i < kBinderSlots; ++i) {
        const uint32_t layer = static_cast<uint32_t>(i % 40);
        const uint32_t expert = static_cast<uint32_t>((i / 40) * 64 + ((i % 40) * 3) % 64);
        const uint64_t off = static_cast<uint64_t>(i) * kSlotBytes;
        if (!fill_slot_meta(store, layer, expert, off, binder_meta[i], err_out)) return false;
        if (!pread_full(lfds.fds[layer], binder_ptr + off, kSlotBytes,
                        static_cast<off_t>(static_cast<uint64_t>(expert) * kSlotBytes))) {
            err_out = "M1 pread binder slot failed";
            return false;
        }
    }

    // Load 192 distinct gate_up blocks (experts in 200..204, disjoint from binder_meta) and bind them once.
    std::vector<LoadedSlotMeta> gpu_meta(kGpuPoolSlots);
    uint8_t *gpu_ptr = static_cast<uint8_t *>(gpu_pool_buf.contents());
    for (size_t i = 0; i < kGpuPoolSlots; ++i) {
        const uint32_t layer = static_cast<uint32_t>(i % 40);
        const uint32_t expert = static_cast<uint32_t>(200 + (i / 40));
        const uint64_t off = static_cast<uint64_t>(i) * kGateUpPackedBytes;
        if (!fill_slot_meta(store, layer, expert, off, gpu_meta[i], err_out)) return false;
        if (!pread_full(lfds.fds[layer], gpu_ptr + off, kGateUpPackedBytes,
                        static_cast<off_t>(static_cast<uint64_t>(expert) * kSlotBytes))) {
            err_out = "M1 pread GPU pool slot failed";
            return false;
        }
        F11KBinding b{off, kGateUpRows, kGateUpK, gpu_meta[i].gu_exc_base, gpu_meta[i].gu_exc_len};
        if (!disp.bind_f11_k_block(gpu_pool_buf, b, cerr)) {
            err_out = "M1 bind GPU pool slot failed: " + cerr.format();
            return false;
        }
    }

    // Deterministic finite BF16 input for GPU pool.
    {
        SplitMix64 rng(0x1122334455667788ULL);
        uint16_t *xp = static_cast<uint16_t *>(x_buf.contents());
        for (int i = 0; i < kGateUpK; ++i) {
            const float v = static_cast<float>(rng.uniform01() * 0.2 - 0.1);
            uint32_t u = 0;
            memcpy(&u, &v, 4);
            xp[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }

    // Prebuild ProjectionViews for the 192 GPU pool slots (gate_up dec4w_s0).
    const F11GemvVariant gu_var{F11DecodeKind::kDec4Words, 0};
    std::vector<ProjectionView> gpu_views(kGpuPoolSlots);
    std::vector<ProjectionBuffers> gpu_bufs(kGpuPoolSlots);
    const BufferSlice x_slice = x_buf.slice(0, static_cast<uint64_t>(kGateUpK) * 2ull);
    const BufferSlice exc_slice = exc_buf.slice(0, exc_buf.bytes());
    for (size_t i = 0; i < kGpuPoolSlots; ++i) {
        ProjectionView &v = gpu_views[i];
        v.route_rank = static_cast<uint32_t>(i % 8);
        v.expert_id = gpu_meta[i].expert;
        v.physical_slot = static_cast<uint32_t>(i);
        v.rows = kGateUpRows;
        v.k = kGateUpK;
        v.layout = WeightLayout::kF11K;
        v.weights = gpu_pool_buf.slice(gpu_meta[i].offset_bytes, kGateUpPackedBytes);
        v.exception_mode = ExceptionBindingMode::kGlobalList;
        v.exceptions = exc_slice;
        v.exception_base = gpu_meta[i].gu_exc_base;
        v.exception_length = gpu_meta[i].gu_exc_len;
        v.input = x_slice;
        v.output_flags = kOutputBf16;
        gpu_bufs[i] = {&gpu_pool_buf, &exc_buf, &x_buf, &y_buf, nullptr};
    }

    // Double-buffered Gate C GPU worker: 64 dispatches (8 eight-way groups) per CB, 2 CBs in flight.
    auto run_gpu_worker = [&](std::atomic<bool> &go,
                              std::atomic<bool> &stop,
                              std::atomic<bool> &reset_stats,
                              uint64_t &out_dispatches,
                              double &out_elapsed_s,
                              std::vector<double> *out_wall_us,
                              std::vector<double> *out_gpu_us) -> bool {
        constexpr size_t kBatchDispatches = 64;
        CommandBatch cbs[2];
        size_t idx = 0;
        uint64_t seq = 0;
        uint64_t dispatches = 0;
        bool has_prev = false;
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        auto t0 = Clock::now();
        bool cleared = false;

        auto finish_cb = [&](int slot) -> bool {
            GemvTiming timing;
            ComputeError werr;
            if (!disp.wait(cbs[slot], timing, werr)) {
                err_out = "M1 GPU wait failed: " + werr.format();
                return false;
            }
            if (reset_stats.load(std::memory_order_acquire) && !cleared) {
                cleared = true;
                dispatches = 0;
                if (out_wall_us) out_wall_us->clear();
                if (out_gpu_us) out_gpu_us->clear();
                t0 = Clock::now();
            }
            dispatches += timing.dispatches;
            if (out_wall_us) out_wall_us->push_back(timing.wall_seconds * 1e6);
            if (out_gpu_us) out_gpu_us->push_back(timing.gpu_seconds * 1e6);
            return true;
        };

        while (!stop.load(std::memory_order_relaxed)) {
            const int cur = static_cast<int>(seq & 1ull);
            const int prev = static_cast<int>((seq + 1ull) & 1ull);
            ComputeError berr;
            if (!disp.begin_batch(cbs[cur], berr)) {
                err_out = "M1 begin_batch failed: " + berr.format();
                return false;
            }
            const uint64_t y_half_off = static_cast<uint64_t>(cur) * 64ull * static_cast<uint64_t>(kGateUpRows) * 2ull;
            for (size_t d = 0; d < kBatchDispatches; ++d) {
                const size_t s = (idx++) % kGpuPoolSlots;
                ProjectionView v = gpu_views[s];
                v.output_bf16 = y_buf.slice(y_half_off + static_cast<uint64_t>(d) * kGateUpRows * 2ull,
                                            static_cast<uint64_t>(kGateUpRows) * 2ull);
                if (!disp.encode_gemv(cbs[cur], v, gpu_bufs[s], gu_var, berr)) {
                    err_out = "M1 encode_gemv failed: " + berr.format();
                    return false;
                }
            }
            if (!disp.commit(cbs[cur], berr)) {
                err_out = "M1 commit failed: " + berr.format();
                return false;
            }
            if (has_prev) {
                if (!finish_cb(prev)) return false;
            }
            has_prev = true;
            ++seq;
        }
        if (has_prev) {
            if (!finish_cb(static_cast<int>((seq + 1ull) & 1ull))) return false;
        }
        out_elapsed_s = sec_since(t0);
        out_dispatches = dispatches;
        return true;
    };

    // Solo GPU baseline: >= 100 ms warmup, then 2.5s measured.
    {
        std::atomic<bool> go{false}, stop{false}, reset_stats{false};
        uint64_t dispatches = 0;
        double elapsed_s = 0.0;
        std::vector<double> wall_us, gpu_us;
        bool gpu_ok = true;
        std::thread tg([&]() {
            gpu_ok = run_gpu_worker(go, stop, reset_stats, dispatches, elapsed_s, &wall_us, &gpu_us);
        });
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        reset_stats.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        stop.store(true, std::memory_order_release);
        tg.join();
        if (!gpu_ok) return false;
        out.solo_gpu.dispatches = dispatches;
        out.solo_gpu.elapsed_s = elapsed_s;
        out.solo_gpu.slots_per_s = static_cast<double>(dispatches) / elapsed_s;
        out.solo_gpu.f11_dram_gbps = (static_cast<double>(dispatches) * kGateUpPackedBytes / 1e9) / elapsed_s;
        out.solo_gpu.bf16_equiv_gbps =
            (static_cast<double>(dispatches) * kGateUpRows * kGateUpK * 2.0 / 1e9) / elapsed_s;
        out.solo_gpu.batch_wall_us = compute_stats(wall_us);
        out.solo_gpu.batch_gpu_us = compute_stats(gpu_us);
        fprintf(stderr, "  Solo GPU (8-way dec4w_s0): %.1f slots/s | %.2f GB/s F11 | %.2f GB/s BF16-eq\n",
                out.solo_gpu.slots_per_s, out.solo_gpu.f11_dram_gbps, out.solo_gpu.bf16_equiv_gbps);
    }

    auto process_slot = [&](bool use_bind, size_t idx, std::string &local_err) -> bool {
        const auto &m = binder_meta[idx];
        if (use_bind) {
            ComputeError lerr;
            F11KBinding b0{m.offset_bytes, kGateUpRows, kGateUpK, m.gu_exc_base, m.gu_exc_len};
            F11KBinding b1{m.offset_bytes + kGateUpPackedBytes, kDownRows, kDownK, m.dn_exc_base, m.dn_exc_len};
            if (!disp.bind_f11_k_block(binder_buf, b0, lerr) ||
                !disp.bind_f11_k_block(binder_buf, b1, lerr)) {
                local_err = lerr.format();
                return false;
            }
        } else {
            const uint8_t *p = binder_ptr + m.offset_bytes;
            const uint32_t c0 = stblcrc::crc32c(0, p, kGateUpPackedBytes);
            const uint32_t c1 = stblcrc::crc32c(0, p + kGateUpPackedBytes, kDownPackedBytes);
            if (c0 != m.gu_crc_block || c1 != m.dn_crc_block) {
                local_err = "CRC32C mismatch on real slot";
                return false;
            }
        }
        return true;
    };

    const int thread_counts[] = {1, 2, 4, 8};
    for (int contended = 0; contended < 2; ++contended) {
        for (int method_idx = 0; method_idx < 2; ++method_idx) {
            const bool use_bind = (method_idx == 0);
            const char *mname = use_bind ? "bind_f11_k_block" : "crc32c";
            for (int nt : thread_counts) {
                RangeThreadPool pool(nt);
                M1Result::Cell cell;
                cell.method = mname;
                cell.threads = nt;
                cell.gpu_contended = (contended == 1);

                std::vector<double> slot_times_ms;
                if (!cell.gpu_contended) {
                    // Warmup >= 50 ms
                    const auto tw0 = Clock::now();
                    for (;;) {
                        std::atomic<bool> ok{true};
                        std::mutex emu;
                        std::string first_err;
                        pool.run([&](int tid, int nthreads) {
                            const size_t per = kBinderSlots / static_cast<size_t>(nthreads);
                            const size_t lo = static_cast<size_t>(tid) * per;
                            const size_t hi = lo + per;
                            std::string lerr;
                            for (size_t i = lo; i < hi; ++i) {
                                if (!process_slot(use_bind, i, lerr)) {
                                    ok.store(false);
                                    std::lock_guard<std::mutex> lk(emu);
                                    if (first_err.empty()) first_err = lerr;
                                    break;
                                }
                            }
                        });
                        if (!ok.load()) {
                            err_out = first_err;
                            return false;
                        }
                        if (us_since(tw0) >= 60000.0) break;
                    }

                    // Timed passes: >= 5 passes and >= 800 ms (capped at 100 passes).
                    const auto tm0 = Clock::now();
                    uint64_t passes = 0;
                    for (;;) {
                        std::vector<double> pass_ms(kBinderSlots, 0.0);
                        std::atomic<bool> ok{true};
                        std::mutex emu;
                        std::string first_err;
                        pool.run([&](int tid, int nthreads) {
                            const size_t per = kBinderSlots / static_cast<size_t>(nthreads);
                            const size_t lo = static_cast<size_t>(tid) * per;
                            const size_t hi = lo + per;
                            std::string lerr;
                            for (size_t i = lo; i < hi; ++i) {
                                const auto ts = Clock::now();
                                if (!process_slot(use_bind, i, lerr)) {
                                    ok.store(false);
                                    std::lock_guard<std::mutex> lk(emu);
                                    if (first_err.empty()) first_err = lerr;
                                    break;
                                }
                                pass_ms[i] = us_since(ts) * 1e-3;
                            }
                        });
                        if (!ok.load()) {
                            err_out = first_err;
                            return false;
                        }
                        slot_times_ms.insert(slot_times_ms.end(), pass_ms.begin(), pass_ms.end());
                        ++passes;
                        const double el_ms = us_since(tm0) * 1e-3;
                        if ((passes >= 5 && el_ms >= 800.0) || passes >= 100) {
                            cell.elapsed_s = el_ms * 1e-3;
                            break;
                        }
                    }
                    cell.passes = passes;
                    cell.slots_processed = passes * kBinderSlots;
                    cell.ms_per_slot = (cell.elapsed_s * 1e3) / static_cast<double>(cell.slots_processed);
                    cell.slots_per_s = static_cast<double>(cell.slots_processed) / cell.elapsed_s;
                    cell.packed_gbps = (static_cast<double>(cell.slots_processed) * kSlotBytes / 1e9) / cell.elapsed_s;
                    cell.slot_ms = compute_stats(slot_times_ms);
                    fprintf(stderr, "  Solo %-16s %dT: %.4f ms/slot | %7.1f slots/s | %6.2f GB/s\n",
                            mname, nt, cell.ms_per_slot, cell.slots_per_s, cell.packed_gbps);
                } else {
                    // Contended with Gate C GPU worker: 150 ms warmup + 2.5 s timed overlap.
                    std::atomic<bool> go{false}, stop{false}, reset_stats{false};
                    uint64_t gpu_dispatches = 0;
                    double gpu_elapsed_s = 0.0;
                    bool gpu_ok = true;
                    std::thread tg([&]() {
                        gpu_ok = run_gpu_worker(go, stop, reset_stats, gpu_dispatches, gpu_elapsed_s, nullptr, nullptr);
                    });

                    std::atomic<uint64_t> slots_done{0};
                    std::atomic<bool> b_ok{true};
                    std::mutex emu;
                    std::string first_err;
                    std::vector<std::vector<double>> per_t_ms(nt);

                    std::vector<std::thread> bth;
                    bth.reserve(nt);
                    for (int t = 0; t < nt; ++t) {
                        bth.emplace_back([&, t]() {
                            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                            const size_t per = kBinderSlots / static_cast<size_t>(nt);
                            const size_t lo = static_cast<size_t>(t) * per;
                            size_t cur = 0;
                            bool cleared = false;
                            std::string lerr;
                            while (!stop.load(std::memory_order_relaxed)) {
                                if (reset_stats.load(std::memory_order_acquire) && !cleared) {
                                    cleared = true;
                                    per_t_ms[t].clear();
                                }
                                const size_t slot_i = lo + (cur % per);
                                ++cur;
                                const auto ts = Clock::now();
                                if (!process_slot(use_bind, slot_i, lerr)) {
                                    b_ok.store(false);
                                    std::lock_guard<std::mutex> lk(emu);
                                    if (first_err.empty()) first_err = lerr;
                                    break;
                                }
                                const double ms = us_since(ts) * 1e-3;
                                if (cleared) {
                                    per_t_ms[t].push_back(ms);
                                    slots_done.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                        });
                    }

                    go.store(true, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                    const auto tw0 = Clock::now();
                    reset_stats.store(true, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2500));
                    stop.store(true, std::memory_order_release);
                    const double b_elapsed_s = sec_since(tw0);
                    tg.join();
                    for (auto &th : bth) th.join();
                    if (!gpu_ok) return false;
                    if (!b_ok.load()) {
                        err_out = first_err;
                        return false;
                    }
                    for (const auto &v : per_t_ms) slot_times_ms.insert(slot_times_ms.end(), v.begin(), v.end());
                    cell.slots_processed = slots_done.load();
                    cell.passes = cell.slots_processed / kBinderSlots;
                    cell.elapsed_s = b_elapsed_s;
                    cell.ms_per_slot = (b_elapsed_s * 1e3) / static_cast<double>(cell.slots_processed);
                    cell.slots_per_s = static_cast<double>(cell.slots_processed) / b_elapsed_s;
                    cell.packed_gbps = (static_cast<double>(cell.slots_processed) * kSlotBytes / 1e9) / b_elapsed_s;
                    cell.slot_ms = compute_stats(slot_times_ms);
                    cell.gpu_dispatches = gpu_dispatches;
                    cell.gpu_slots_per_s = static_cast<double>(gpu_dispatches) / gpu_elapsed_s;
                    cell.gpu_f11_dram_gbps =
                        (static_cast<double>(gpu_dispatches) * kGateUpPackedBytes / 1e9) / gpu_elapsed_s;
                    cell.gpu_bf16_equiv_gbps =
                        (static_cast<double>(gpu_dispatches) * kGateUpRows * kGateUpK * 2.0 / 1e9) / gpu_elapsed_s;
                    cell.gpu_retention = cell.gpu_slots_per_s / out.solo_gpu.slots_per_s;
                    fprintf(stderr,
                            "  GateC %-15s %dT: %.4f ms/slot | %7.1f slots/s | %6.2f GB/s | GPU ret %.1f%%\n",
                            mname, nt, cell.ms_per_slot, cell.slots_per_s, cell.packed_gbps,
                            cell.gpu_retention * 100.0);
                }
                out.cells.push_back(std::move(cell));
            }
        }
    }
    out.passed = true;
    return true;
}

// -----------------------------------------------------------------------------
// Measurement 6: Residency (6,857 slots = 29,996,138,496 B for 10 minutes)
// -----------------------------------------------------------------------------

struct M6Result {
    bool passed = false;
    bool allocated = false;
    bool stopped_early = false;
    std::string stop_reason;
    double target_seconds = 600.0;
    double actual_seconds = 0.0;
    int reader_qd = 8;
    uint64_t allocated_bytes = 0;
    uint64_t initial_fill_s = 0;
    double initial_fill_gbps = 0.0;
    uint64_t total_reads = 0;
    uint64_t total_gemv_batches = 0;
    uint64_t total_gemv_dispatches = 0;
    double avg_ssd_read_gbps = 0.0;
    double avg_gpu_f11_dram_gbps = 0.0;
    double avg_gpu_bf16_equiv_gbps = 0.0;
    Stats read_us;
    Stats bind_us;
    Stats gemv_batch_wall_us;
    Stats gemv_batch_gpu_us;
    VmStatsSnapshot vm_start;
    VmStatsSnapshot vm_end;

    struct Window {
        double t_s = 0.0;
        uint64_t reads = 0;
        uint64_t batches = 0;
        double ssd_gbps = 0.0;
        double gpu_f11_dram_gbps = 0.0;
        double gpu_bf16_equiv_gbps = 0.0;
        double read_p50_us = 0.0;
        double batch_wall_p50_us = 0.0;
        int64_t d_compressions = 0;
        int64_t d_decompressions = 0;
        int64_t d_pageouts = 0;
        int64_t d_swapins = 0;
        int64_t d_swapouts = 0;
        int pressure = 0;
    };
    std::vector<Window> windows;

    struct Outlier {
        std::string kind;  // "read", "gemv_batch_wall", or "gemv_batch_gpu"
        double t_s = 0.0;
        double value_us = 0.0;
        double ratio_to_median = 0.0;
    };
    uint64_t read_outlier_count = 0;
    uint64_t gemv_wall_outlier_count = 0;
    uint64_t gemv_gpu_outlier_count = 0;
    std::vector<Outlier> outliers;

    std::string json() const {
        std::ostringstream os;
        auto d64 = [](uint64_t b, uint64_t a) { return static_cast<int64_t>(b) - static_cast<int64_t>(a); };
        os << "{\"passed\":" << (passed ? "true" : "false")
           << ",\"allocated\":" << (allocated ? "true" : "false")
           << ",\"stopped_early\":" << (stopped_early ? "true" : "false")
           << ",\"stop_reason\":" << json_escape(stop_reason)
           << ",\"target_seconds\":" << json_num(target_seconds, 1)
           << ",\"actual_seconds\":" << json_num(actual_seconds, 3)
           << ",\"slots\":" << kCacheCapacitySlots
           << ",\"allocated_bytes\":" << allocated_bytes
           << ",\"reader_qd\":" << reader_qd
           << ",\"initial_fill_gbps\":" << json_num(initial_fill_gbps, 3)
           << ",\"total_reads\":" << total_reads
           << ",\"total_gemv_batches\":" << total_gemv_batches
           << ",\"total_gemv_dispatches\":" << total_gemv_dispatches
           << ",\"avg_ssd_read_gbps\":" << json_num(avg_ssd_read_gbps, 3)
           << ",\"avg_gpu_f11_dram_gbps\":" << json_num(avg_gpu_f11_dram_gbps, 3)
           << ",\"avg_gpu_bf16_equiv_gbps\":" << json_num(avg_gpu_bf16_equiv_gbps, 3)
           << ",\"read_us\":" << stats_json(read_us, 2)
           << ",\"bind_us\":" << stats_json(bind_us, 2)
           << ",\"gemv_batch_wall_us\":" << stats_json(gemv_batch_wall_us, 2)
           << ",\"gemv_batch_gpu_us\":" << stats_json(gemv_batch_gpu_us, 2)
           << ",\"vm_start\":" << vm_stats_json(vm_start)
           << ",\"vm_end\":" << vm_stats_json(vm_end)
           << ",\"vm_deltas\":{"
           << "\"compressions\":" << d64(vm_end.compressions, vm_start.compressions)
           << ",\"decompressions\":" << d64(vm_end.decompressions, vm_start.decompressions)
           << ",\"pageouts\":" << d64(vm_end.pageouts, vm_start.pageouts)
           << ",\"swapins\":" << d64(vm_end.swapins, vm_start.swapins)
           << ",\"swapouts\":" << d64(vm_end.swapouts, vm_start.swapouts)
           << ",\"pageins\":" << d64(vm_end.pageins, vm_start.pageins) << "}"
           << ",\"outlier_threshold_multiple\":5.0"
           << ",\"read_outlier_count\":" << read_outlier_count
           << ",\"gemv_wall_outlier_count\":" << gemv_wall_outlier_count
           << ",\"gemv_gpu_outlier_count\":" << gemv_gpu_outlier_count
           << ",\"windows\":[";
        for (size_t i = 0; i < windows.size(); ++i) {
            const auto &w = windows[i];
            os << (i ? "," : "") << "{\"t_s\":" << json_num(w.t_s, 1)
               << ",\"reads\":" << w.reads
               << ",\"batches\":" << w.batches
               << ",\"ssd_gbps\":" << json_num(w.ssd_gbps, 3)
               << ",\"gpu_f11_dram_gbps\":" << json_num(w.gpu_f11_dram_gbps, 3)
               << ",\"gpu_bf16_equiv_gbps\":" << json_num(w.gpu_bf16_equiv_gbps, 3)
               << ",\"read_p50_us\":" << json_num(w.read_p50_us, 1)
               << ",\"batch_wall_p50_us\":" << json_num(w.batch_wall_p50_us, 1)
               << ",\"d_compressions\":" << w.d_compressions
               << ",\"d_decompressions\":" << w.d_decompressions
               << ",\"d_pageouts\":" << w.d_pageouts
               << ",\"d_swapins\":" << w.d_swapins
               << ",\"d_swapouts\":" << w.d_swapouts
               << ",\"pressure\":" << w.pressure << "}";
        }
        os << "],\"outliers\":[";
        for (size_t i = 0; i < outliers.size(); ++i) {
            const auto &o = outliers[i];
            os << (i ? "," : "") << "{\"kind\":" << json_escape(o.kind)
               << ",\"t_s\":" << json_num(o.t_s, 3)
               << ",\"value_us\":" << json_num(o.value_us, 2)
               << ",\"ratio_to_median\":" << json_num(o.ratio_to_median, 4) << "}";
        }
        os << "]}";
        return os.str();
    }
};

inline bool run_measurement_6(const stbl::metal::compute::Dispatcher &disp,
                              const stbl::metal::weights::WeightStore &store,
                              const LayerFds &lfds,
                              double duration_seconds,
                              M6Result &out,
                              std::string &err_out) {
    using namespace stbl::metal::compute;
    using namespace stbl::metal::weights;
    out = M6Result{};
    out.target_seconds = duration_seconds;
    out.reader_qd = 8;
    fprintf(stderr, "=== Measurement 6: Residency (%llu slots = %llu B for %.1fs) ===\n",
            static_cast<unsigned long long>(kCacheCapacitySlots),
            static_cast<unsigned long long>(kCacheCapacityBytes),
            duration_seconds);

    DeviceBuffer cache_buf, exc_buf, x_buf, y_buf;
    ComputeError cerr;
    const uint64_t exc_total = store.catalog().expert_store.esc_total;
    if (!disp.alloc_shared(kCacheCapacityBytes, cache_buf, cerr)) {
        out.allocated = false;
        out.stopped_early = true;
        out.stop_reason = "cache buffer allocation failed: " + cerr.format();
        out.passed = false;
        fprintf(stderr, "WARN: M6 allocation failed: %s\n", out.stop_reason.c_str());
        return true;  // Carry on cleanly as instructed.
    }
    out.allocated = true;
    out.allocated_bytes = cache_buf.bytes();

    constexpr size_t kDispatchesPerBatch = 64;
    if (!disp.alloc_shared(exc_total + f11::kSlack, exc_buf, cerr) ||
        !disp.alloc_shared(static_cast<uint64_t>(kGateUpK) * 2ull, x_buf, cerr) ||
        !disp.alloc_shared(kDispatchesPerBatch * static_cast<uint64_t>(kGateUpRows) * 2ull, y_buf, cerr)) {
        out.stopped_early = true;
        out.stop_reason = "auxiliary buffer allocation failed: " + cerr.format();
        return true;
    }

    {
        ExpertDescriptor d0;
        Error werr;
        if (!store.locate_expert(ExpertGroup::kMain, 0, 0, d0, werr) ||
            !store.read_into({d0.combined_exception_range.file_id, 0, exc_total},
                             static_cast<uint8_t *>(exc_buf.contents()), exc_total, werr)) {
            err_out = "M6 exc.bin read failed: " + werr.format();
            return false;
        }
        memset(static_cast<uint8_t *>(exc_buf.contents()) + exc_total, 0, f11::kSlack);

        SplitMix64 rng(0x6857685768576857ULL);
        uint16_t *xp = static_cast<uint16_t *>(x_buf.contents());
        for (int i = 0; i < kGateUpK; ++i) {
            const float v = static_cast<float>(rng.uniform01() * 0.2 - 0.1);
            uint32_t u = 0;
            memcpy(&u, &v, 4);
            xp[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
    }

    struct alignas(64) SlotLock {
        std::mutex mu;
        uint32_t gpu_pins = 0;
        bool writing = false;
        LoadedSlotMeta meta;
    };
    std::vector<SlotLock> slots(kCacheCapacitySlots);
    uint8_t *cache_ptr = static_cast<uint8_t *>(cache_buf.contents());

    // Initial fill + bind of all 6,857 slots across 8 threads.
    {
        const auto t_fill = Clock::now();
        RangeThreadPool pool(8);
        std::atomic<uint64_t> next_slot{0};
        std::atomic<bool> ok{true};
        std::mutex emu;
        std::string first_err;
        pool.run([&](int, int) {
            std::string lerr;
            ComputeError lcerr;
            for (;;) {
                const uint64_t s = next_slot.fetch_add(1, std::memory_order_relaxed);
                if (s >= kCacheCapacitySlots) break;
                const uint32_t layer = static_cast<uint32_t>(s % 40ull);
                const uint32_t expert = static_cast<uint32_t>((s / 40ull) % 256ull);
                const uint64_t off = s * kSlotBytes;
                if (!fill_slot_meta(store, layer, expert, off, slots[s].meta, lerr) ||
                    !pread_full(lfds.fds[layer], cache_ptr + off, kSlotBytes,
                                static_cast<off_t>(static_cast<uint64_t>(expert) * kSlotBytes))) {
                    ok.store(false);
                    std::lock_guard<std::mutex> lk(emu);
                    if (first_err.empty()) first_err = lerr.empty() ? "M6 initial fill pread failed" : lerr;
                    break;
                }
                F11KBinding b{off, kGateUpRows, kGateUpK, slots[s].meta.gu_exc_base, slots[s].meta.gu_exc_len};
                if (!disp.bind_f11_k_block(cache_buf, b, lcerr)) {
                    ok.store(false);
                    std::lock_guard<std::mutex> lk(emu);
                    if (first_err.empty()) first_err = lcerr.format();
                    break;
                }
            }
        });
        if (!ok.load()) {
            err_out = first_err;
            return false;
        }
        const double fill_s = sec_since(t_fill);
        out.initial_fill_gbps = (static_cast<double>(kCacheCapacityBytes) / 1e9) / fill_s;
        fprintf(stderr, "  Initial fill+bind of %llu slots took %.2f s (%.2f GB/s effective)\n",
                static_cast<unsigned long long>(kCacheCapacitySlots), fill_s, out.initial_fill_gbps);
    }

    struct TimedEvent {
        double t_s = 0.0;
        double value_us = 0.0;
    };
    struct BatchEvent {
        double t_s = 0.0;
        double wall_us = 0.0;
        double gpu_us = 0.0;
    };

    const F11GemvVariant gu_var{F11DecodeKind::kDec4Words, 0};
    const BufferSlice x_slice = x_buf.slice(0, static_cast<uint64_t>(kGateUpK) * 2ull);
    const BufferSlice exc_slice = exc_buf.slice(0, exc_buf.bytes());

    std::atomic<bool> go{false}, stop{false}, record{false};
    Clock::time_point t_measure_start;

    std::vector<std::vector<TimedEvent>> reader_events(out.reader_qd);
    std::vector<std::vector<double>> reader_bind_us(out.reader_qd);
    std::atomic<bool> io_ok{true};
    std::mutex err_mu;
    std::string thread_err;

    std::vector<std::thread> readers;
    for (int tid = 0; tid < out.reader_qd; ++tid) {
        readers.emplace_back([&, tid]() {
            SplitMix64 rng(0x90010000ULL + static_cast<uint64_t>(tid) * 1337ULL);
            reader_events[tid].reserve(65536);
            reader_bind_us[tid].reserve(65536);
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();

            while (!stop.load(std::memory_order_relaxed)) {
                uint64_t s = 0;
                bool acquired = false;
                for (int tries = 0; tries < 32; ++tries) {
                    const uint64_t cand = rng.next() % kCacheCapacitySlots;
                    std::lock_guard<std::mutex> lk(slots[cand].mu);
                    if (slots[cand].gpu_pins == 0 && !slots[cand].writing) {
                        slots[cand].writing = true;
                        s = cand;
                        acquired = true;
                        break;
                    }
                }
                if (!acquired) {
                    std::this_thread::yield();
                    continue;
                }

                const uint32_t layer = static_cast<uint32_t>(rng.next() % 40ull);
                const uint32_t expert = static_cast<uint32_t>(rng.next() % 256ull);
                LoadedSlotMeta new_meta;
                std::string lerr;
                const uint64_t off = s * kSlotBytes;
                if (!fill_slot_meta(store, layer, expert, off, new_meta, lerr)) {
                    io_ok.store(false);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (thread_err.empty()) thread_err = lerr;
                    {
                        std::lock_guard<std::mutex> slk(slots[s].mu);
                        slots[s].writing = false;
                    }
                    break;
                }
                const auto tr0 = Clock::now();
                const bool ok_read = pread_full(lfds.fds[layer], cache_ptr + off, kSlotBytes,
                                                static_cast<off_t>(static_cast<uint64_t>(expert) * kSlotBytes));
                const double r_us = us_since(tr0);

                double b_us = 0.0;
                bool ok_bind = false;
                if (ok_read) {
                    const auto tb0 = Clock::now();
                    ComputeError lcerr;
                    F11KBinding b{off, kGateUpRows, kGateUpK, new_meta.gu_exc_base, new_meta.gu_exc_len};
                    ok_bind = disp.bind_f11_k_block(cache_buf, b, lcerr);
                    b_us = us_since(tb0);
                    if (!ok_bind) lerr = lcerr.format();
                } else {
                    lerr = "M6 loop pread failed";
                }

                {
                    std::lock_guard<std::mutex> lk(slots[s].mu);
                    if (ok_read && ok_bind) slots[s].meta = new_meta;
                    slots[s].writing = false;
                }

                if (!ok_read || !ok_bind) {
                    io_ok.store(false);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (thread_err.empty()) thread_err = lerr;
                    break;
                }
                if (record.load(std::memory_order_acquire)) {
                    const double t_rel = sec_since(t_measure_start);
                    reader_events[tid].push_back({t_rel, r_us});
                    reader_bind_us[tid].push_back(b_us);
                }
            }
        });
    }

    std::vector<BatchEvent> batch_events;
    batch_events.reserve(500000);
    std::atomic<bool> gpu_ok{true};
    std::thread gpu_thread([&]() {
        SplitMix64 rng(0xa5a5a5a55a5a5a5aULL);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();

        uint64_t pinned_slots[kDispatchesPerBatch];
        while (!stop.load(std::memory_order_relaxed)) {
            size_t n_pinned = 0;
            while (n_pinned < kDispatchesPerBatch && !stop.load(std::memory_order_relaxed)) {
                const uint64_t cand = rng.next() % kCacheCapacitySlots;
                std::lock_guard<std::mutex> lk(slots[cand].mu);
                if (!slots[cand].writing) {
                    ++slots[cand].gpu_pins;
                    pinned_slots[n_pinned++] = cand;
                }
            }
            if (n_pinned < kDispatchesPerBatch) {
                for (size_t i = 0; i < n_pinned; ++i) {
                    std::lock_guard<std::mutex> lk(slots[pinned_slots[i]].mu);
                    --slots[pinned_slots[i]].gpu_pins;
                }
                break;
            }

            CommandBatch cb;
            ComputeError berr;
            bool ok = disp.begin_batch(cb, berr);
            for (size_t d = 0; ok && d < kDispatchesPerBatch; ++d) {
                const LoadedSlotMeta &m = slots[pinned_slots[d]].meta;
                ProjectionView v;
                v.route_rank = static_cast<uint32_t>(d % 8);
                v.expert_id = m.expert;
                v.physical_slot = static_cast<uint32_t>(pinned_slots[d]);
                v.rows = kGateUpRows;
                v.k = kGateUpK;
                v.layout = WeightLayout::kF11K;
                v.weights = cache_buf.slice(m.offset_bytes, kGateUpPackedBytes);
                v.exception_mode = ExceptionBindingMode::kGlobalList;
                v.exceptions = exc_slice;
                v.exception_base = m.gu_exc_base;
                v.exception_length = m.gu_exc_len;
                v.input = x_slice;
                v.output_bf16 = y_buf.slice(static_cast<uint64_t>(d) * kGateUpRows * 2ull,
                                            static_cast<uint64_t>(kGateUpRows) * 2ull);
                v.output_flags = kOutputBf16;
                ok = disp.encode_gemv(cb, v, {&cache_buf, &exc_buf, &x_buf, &y_buf, nullptr}, gu_var, berr);
            }
            GemvTiming timing;
            if (ok) ok = disp.commit(cb, berr) && disp.wait(cb, timing, berr);

            for (size_t i = 0; i < n_pinned; ++i) {
                std::lock_guard<std::mutex> lk(slots[pinned_slots[i]].mu);
                --slots[pinned_slots[i]].gpu_pins;
            }
            if (!ok) {
                gpu_ok.store(false);
                std::lock_guard<std::mutex> lk(err_mu);
                if (thread_err.empty()) thread_err = "M6 GPU batch failed: " + berr.format();
                break;
            }
            if (record.load(std::memory_order_acquire)) {
                batch_events.push_back({sec_since(t_measure_start), timing.wall_seconds * 1e6,
                                        timing.gpu_seconds * 1e6});
            }
        }
    });

    // Warmup 200 ms, then capture vm_start and start timed recording.
    go.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    out.vm_start = sample_vm_stats();
    t_measure_start = Clock::now();
    record.store(true, std::memory_order_release);

    // Monitor in 10s (or shorter at end) ticks until duration_seconds elapsed or hard swap.
    struct TickVmSample {
        double t_s = 0.0;
        VmStatsSnapshot vm;
    };
    std::vector<TickVmSample> vm_ticks;
    const double tick_s = std::min(10.0, std::max(1.0, duration_seconds));
    while (!stop.load(std::memory_order_acquire)) {
        const double el = sec_since(t_measure_start);
        if (el >= duration_seconds || !io_ok.load() || !gpu_ok.load()) break;
        const double rem = duration_seconds - el;
        const auto sleep_ms = static_cast<int>(std::min(tick_s, rem) * 1000.0);
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));

        const VmStatsSnapshot vm_now = sample_vm_stats();
        vm_ticks.push_back({sec_since(t_measure_start), vm_now});
        const uint64_t d_swap = (vm_now.swapins - out.vm_start.swapins) + (vm_now.swapouts - out.vm_start.swapouts);
        if (vm_now.pressure_level >= 4 || d_swap > 65536ull) {
            out.stopped_early = true;
            out.stop_reason = vm_now.pressure_level >= 4
                                  ? "critical memory pressure (level >= 4)"
                                  : "excessive swap activity (> 65536 pages)";
            break;
        }
    }

    out.actual_seconds = sec_since(t_measure_start);
    stop.store(true, std::memory_order_release);
    for (auto &r : readers) r.join();
    gpu_thread.join();
    out.vm_end = sample_vm_stats();

    if (!io_ok.load() || !gpu_ok.load()) {
        err_out = thread_err;
        return false;
    }

    // Aggregate all reads and batches.
    std::vector<TimedEvent> all_reads;
    std::vector<double> all_read_us, all_bind_us, all_batch_wall_us, all_batch_gpu_us;
    for (int tid = 0; tid < out.reader_qd; ++tid) {
        all_reads.insert(all_reads.end(), reader_events[tid].begin(), reader_events[tid].end());
        all_bind_us.insert(all_bind_us.end(), reader_bind_us[tid].begin(), reader_bind_us[tid].end());
    }
    all_read_us.reserve(all_reads.size());
    for (const auto &re : all_reads) all_read_us.push_back(re.value_us);
    all_batch_wall_us.reserve(batch_events.size());
    all_batch_gpu_us.reserve(batch_events.size());
    for (const auto &be : batch_events) {
        all_batch_wall_us.push_back(be.wall_us);
        all_batch_gpu_us.push_back(be.gpu_us);
    }

    out.total_reads = all_reads.size();
    out.total_gemv_batches = batch_events.size();
    out.total_gemv_dispatches = batch_events.size() * kDispatchesPerBatch;
    out.avg_ssd_read_gbps = (static_cast<double>(out.total_reads) * kSlotBytes / 1e9) / out.actual_seconds;
    out.avg_gpu_f11_dram_gbps =
        (static_cast<double>(out.total_gemv_dispatches) * kGateUpPackedBytes / 1e9) / out.actual_seconds;
    out.avg_gpu_bf16_equiv_gbps =
        (static_cast<double>(out.total_gemv_dispatches) * kGateUpRows * kGateUpK * 2.0 / 1e9) / out.actual_seconds;

    out.read_us = compute_stats(all_read_us);
    out.bind_us = compute_stats(all_bind_us);
    out.gemv_batch_wall_us = compute_stats(all_batch_wall_us);
    out.gemv_batch_gpu_us = compute_stats(all_batch_gpu_us);

    // Build time windows matching vm_ticks (or 10s buckets across actual_seconds).
    const double bucket_s = tick_s;
    const size_t n_buckets = std::max<size_t>(1, vm_ticks.size());
    std::vector<std::vector<double>> win_reads(n_buckets), win_batches(n_buckets);
    for (const auto &re : all_reads) {
        size_t b = static_cast<size_t>(re.t_s / bucket_s);
        if (b >= n_buckets) b = n_buckets - 1;
        win_reads[b].push_back(re.value_us);
    }
    for (const auto &be : batch_events) {
        size_t b = static_cast<size_t>(be.t_s / bucket_s);
        if (b >= n_buckets) b = n_buckets - 1;
        win_batches[b].push_back(be.wall_us);
    }
    VmStatsSnapshot prev_vm = out.vm_start;
    double prev_t = 0.0;
    for (size_t b = 0; b < n_buckets; ++b) {
        const double t1 = b < vm_ticks.size() ? vm_ticks[b].t_s : out.actual_seconds;
        const VmStatsSnapshot &cur_vm = b < vm_ticks.size() ? vm_ticks[b].vm : out.vm_end;
        const double dt = std::max(1e-3, t1 - prev_t);
        M6Result::Window w;
        w.t_s = t1;
        w.reads = win_reads[b].size();
        w.batches = win_batches[b].size();
        w.ssd_gbps = (static_cast<double>(w.reads) * kSlotBytes / 1e9) / dt;
        w.gpu_f11_dram_gbps = (static_cast<double>(w.batches) * kDispatchesPerBatch * kGateUpPackedBytes / 1e9) / dt;
        w.gpu_bf16_equiv_gbps =
            (static_cast<double>(w.batches) * kDispatchesPerBatch * kGateUpRows * kGateUpK * 2.0 / 1e9) / dt;
        w.read_p50_us = compute_quantile(win_reads[b], 0.5);
        w.batch_wall_p50_us = compute_quantile(win_batches[b], 0.5);
        w.d_compressions = static_cast<int64_t>(cur_vm.compressions) - static_cast<int64_t>(prev_vm.compressions);
        w.d_decompressions = static_cast<int64_t>(cur_vm.decompressions) - static_cast<int64_t>(prev_vm.decompressions);
        w.d_pageouts = static_cast<int64_t>(cur_vm.pageouts) - static_cast<int64_t>(prev_vm.pageouts);
        w.d_swapins = static_cast<int64_t>(cur_vm.swapins) - static_cast<int64_t>(prev_vm.swapins);
        w.d_swapouts = static_cast<int64_t>(cur_vm.swapouts) - static_cast<int64_t>(prev_vm.swapouts);
        w.pressure = cur_vm.pressure_level;
        out.windows.push_back(w);
        prev_vm = cur_vm;
        prev_t = t1;
    }

    // Collect every latency outlier (> 5x median).
    const double r_thresh = out.read_us.p50 * 5.0;
    const double bw_thresh = out.gemv_batch_wall_us.p50 * 5.0;
    const double bg_thresh = out.gemv_batch_gpu_us.p50 * 5.0;
    for (const auto &re : all_reads) {
        if (r_thresh > 0.0 && re.value_us > r_thresh) {
            ++out.read_outlier_count;
            out.outliers.push_back({"read", re.t_s, re.value_us, re.value_us / out.read_us.p50});
        }
    }
    for (const auto &be : batch_events) {
        if (bw_thresh > 0.0 && be.wall_us > bw_thresh) {
            ++out.gemv_wall_outlier_count;
            out.outliers.push_back({"gemv_batch_wall", be.t_s, be.wall_us, be.wall_us / out.gemv_batch_wall_us.p50});
        }
        if (bg_thresh > 0.0 && be.gpu_us > bg_thresh) {
            ++out.gemv_gpu_outlier_count;
            out.outliers.push_back({"gemv_batch_gpu", be.t_s, be.gpu_us, be.gpu_us / out.gemv_batch_gpu_us.p50});
        }
    }

    fprintf(stderr,
            "  M6 done (%.1fs): %llu reads (%.2f GB/s, p50 %.1f us), %llu batches (%.2f GB/s F11, %.2f GB/s BF16-eq, p50 %.1f us), "
            "outliers(read=%llu, wall=%llu, gpu=%llu)\n",
            out.actual_seconds, static_cast<unsigned long long>(out.total_reads), out.avg_ssd_read_gbps, out.read_us.p50,
            static_cast<unsigned long long>(out.total_gemv_batches), out.avg_gpu_f11_dram_gbps,
            out.avg_gpu_bf16_equiv_gbps, out.gemv_batch_wall_us.p50,
            static_cast<unsigned long long>(out.read_outlier_count),
            static_cast<unsigned long long>(out.gemv_wall_outlier_count),
            static_cast<unsigned long long>(out.gemv_gpu_outlier_count));
    out.passed = !out.stopped_early;
    return true;
}

}  // namespace stbl::metal::phase3
