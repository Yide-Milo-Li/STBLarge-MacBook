#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace stbl_vk {

struct IoPiece {
    int fd = -1;
    uint64_t file_off = 0;
    size_t len = 0;
    uint8_t *dst = nullptr;
};

enum class IoJobState : int {
    Queued = 0,
    Reading = 1,
    Done = 2,
    Cancelled = 3,
    Failed = 4,
};

struct ExpertIoJob {
    int key = -1;            // layer * stride + expert_id
    int layer = -1;
    int slot = -1;
    std::vector<IoPiece> pieces;
    std::atomic<int> state{(int)IoJobState::Queued};
    std::atomic<bool> is_prefetch{false};
    std::atomic<bool> cancel_req{false};
    bool failed_req = false;
    int submitted = 0;
    int completed = 0;
    int inflight = 0;
    int err = 0;
    size_t total_bytes = 0;
};

struct IoCoordStats {
    uint64_t demand_bytes = 0;
    uint64_t prefetch_bytes = 0;
    uint64_t raw_cqe_bytes = 0;
    uint64_t prefetch_jobs_submitted = 0;
    uint64_t prefetch_jobs_hit = 0;
    uint64_t prefetch_jobs_cancelled = 0;
    uint64_t direct_zero_copy_pieces = 0;
    uint64_t direct_bounce_pieces = 0;
};

// Persistent background priority io_uring O_DIRECT coordinator (QD64, 2 MiB pieces,
// 4 parallel copy threads; queue depth and bounce pool tuned on Apple M4 Max Linux NVMe + Borealis Vulkan).
// Demand pieces ALWAYS preempt Prefetch pieces; stale prefetches cancel cleanly;
// in-flight prefetches can be promoted to Demand without re-reading from NVMe.
class VkIoCoord {
   public:
    static constexpr size_t kPieceBytes = 2u * 1024u * 1024u;        // 2 MiB bounced pieces
    static constexpr size_t kDirectPieceBytes = 2u * 1024u * 1024u;  // 2 MiB pieces
    static constexpr unsigned kQueueDepth = 64;                      // max concurrent NVMe SQEs
    static constexpr unsigned kBounceSlots = 96;                     // 64 NVMe + 32 parallel copy headroom
    static constexpr unsigned kCopyThreads = 4;                      // lock-free parallel memcpy workers
    static constexpr unsigned kMaxPrefetchInflight = 2;  // cap speculative NVMe depth to avoid head-of-line blocking

    VkIoCoord() = default;
    ~VkIoCoord();

    VkIoCoord(const VkIoCoord &) = delete;
    VkIoCoord &operator=(const VkIoCoord &) = delete;

    void start();
    void stop();

    // Split raw segment descriptors into <= 2 MiB IoPieces and enqueue.
    void submit_demand(const std::shared_ptr<ExpertIoJob> &job);
    // Atomically enqueue all demand jobs for a layer in one lock/wakeup so worker_loop submits
    // the entire burst in a single io_uring_submit instead of stalling on expert #1's CQE.
    void submit_demand_batch(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs);
    void submit_prefetch(const std::shared_ptr<ExpertIoJob> &job);

    // Promote an already queued/reading prefetch job to demand priority.
    void promote_to_demand(const std::shared_ptr<ExpertIoJob> &job);

    // Cancel queued/unstarted pieces of a prefetch job.
    void cancel_job(const std::shared_ptr<ExpertIoJob> &job);

    // Wait until all jobs in `jobs` reach Done or Failed (throws on Failed).
    void wait_jobs(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs);

    // Wait until at least one job with launched[i] == 0 reaches Done or Failed (throws on Failed).
    // Returns index i of a newly Done job, or -1 if all jobs are already marked launched.
    int wait_any_done(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs,
                      const std::vector<uint8_t> &launched);

    // Wait until a single job has zero in-flight kernel SQEs (safe to reuse slot).
    void wait_quiesced(const std::shared_ptr<ExpertIoJob> &job);

    IoCoordStats stats() const;
    void reset_stats();

   private:
    struct PendingPiece {
        std::shared_ptr<ExpertIoJob> job;
        size_t piece_idx = 0;
    };

    struct BounceSlot {
        uint8_t *buf = nullptr;
        size_t cap = 0;
        bool busy = false;
        std::shared_ptr<ExpertIoJob> job;
        size_t piece_idx = 0;
        uint8_t *dst = nullptr;
        size_t lead = 0;
        size_t copy_len = 0;
        size_t aligned_len = 0;
        bool direct = false;
        bool was_prefetch = false;
    };

    void worker_loop();
    void copy_loop();
    static void split_into_pieces(const std::shared_ptr<ExpertIoJob> &job);

    mutable std::mutex mu_;
    std::condition_variable cv_worker_;
    std::condition_variable cv_copy_;
    std::condition_variable cv_done_;
    bool running_ = false;
    bool stop_req_ = false;
    bool stop_copy_ = false;
    bool init_done_ = false;
    int init_err_ = 0;
    std::thread th_;
    std::thread copy_ths_[kCopyThreads];

    std::deque<PendingPiece> demand_q_;
    std::deque<PendingPiece> prefetch_q_;
    std::deque<unsigned> copy_q_;

    // Fixed bounce pool (kBounceSlots slots of kPieceBytes + 8 KiB)
    BounceSlot slots_[kBounceSlots]{};

    std::atomic<uint64_t> demand_bytes_{0};
    std::atomic<uint64_t> prefetch_bytes_{0};
    std::atomic<uint64_t> raw_cqe_bytes_{0};
    std::atomic<uint64_t> prefetch_jobs_submitted_{0};
    std::atomic<uint64_t> prefetch_jobs_hit_{0};
    std::atomic<uint64_t> prefetch_jobs_cancelled_{0};
    std::atomic<uint64_t> direct_zero_copy_pieces_{0};
    std::atomic<uint64_t> direct_bounce_pieces_{0};
};

}  // namespace stbl_vk
