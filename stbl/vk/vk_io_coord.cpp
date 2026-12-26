#include "vk_io_coord.h"

#include <errno.h>
#include <liburing.h>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace stbl_vk {

namespace {
inline size_t align_up(size_t v, size_t a) { return ((v + a - 1) / a) * a; }
}  // namespace

VkIoCoord::~VkIoCoord() { stop(); }

void VkIoCoord::start() {
    std::unique_lock<std::mutex> lk(mu_);
    if (running_) return;
    const size_t slot_cap = align_up(kPieceBytes + 8192, 4096);
    for (unsigned i = 0; i < kBounceSlots; i++) {
        void *p = nullptr;
        if (posix_memalign(&p, 4096, slot_cap) != 0 || !p) {
            throw std::runtime_error("VkIoCoord: posix_memalign failed");
        }
        slots_[i].buf = (uint8_t *)p;
        slots_[i].cap = slot_cap;
        slots_[i].busy = false;
    }
    stop_req_ = false;
    stop_copy_ = false;
    init_done_ = false;
    init_err_ = 0;
    running_ = true;
    th_ = std::thread(&VkIoCoord::worker_loop, this);
    cv_done_.wait(lk, [&] { return init_done_; });
    if (init_err_ != 0) {
        int err = init_err_;
        lk.unlock();
        if (th_.joinable()) th_.join();
        lk.lock();
        for (unsigned i = 0; i < kBounceSlots; i++) {
            if (slots_[i].buf) {
                std::free(slots_[i].buf);
                slots_[i].buf = nullptr;
                slots_[i].cap = 0;
                slots_[i].busy = false;
            }
        }
        running_ = false;
        throw std::runtime_error("VkIoCoord: io_uring_queue_init failed errno=" + std::to_string(err));
    }
    for (unsigned c = 0; c < kCopyThreads; c++) {
        copy_ths_[c] = std::thread(&VkIoCoord::copy_loop, this);
    }
}

void VkIoCoord::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) return;
        stop_req_ = true;
    }
    cv_worker_.notify_all();
    if (th_.joinable()) th_.join();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_copy_ = true;
    }
    cv_copy_.notify_all();
    for (unsigned c = 0; c < kCopyThreads; c++) {
        if (copy_ths_[c].joinable()) copy_ths_[c].join();
    }
    std::lock_guard<std::mutex> lk(mu_);
    demand_q_.clear();
    prefetch_q_.clear();
    copy_q_.clear();
    for (unsigned i = 0; i < kBounceSlots; i++) {
        if (slots_[i].buf) {
            std::free(slots_[i].buf);
            slots_[i].buf = nullptr;
            slots_[i].cap = 0;
            slots_[i].busy = false;
            slots_[i].job.reset();
        }
    }
    running_ = false;
}

void VkIoCoord::split_into_pieces(const std::shared_ptr<ExpertIoJob> &job) {
    std::vector<IoPiece> out;
    out.reserve(job->pieces.size() * 4);
    size_t tot = 0;
    for (const IoPiece &seg : job->pieces) {
        const bool is_direct = ((seg.file_off & 4095ULL) == 0ULL) &&
                               (((uintptr_t)seg.dst & 4095ULL) == 0ULL) &&
                               ((seg.len & 4095ULL) == 0ULL);
        const size_t max_chunk = is_direct ? kDirectPieceBytes : kPieceBytes;
        size_t off = 0;
        while (off < seg.len) {
            // Align split boundaries to 4096B file pages so adjacent pieces never re-read an overlapping edge page
            uint64_t cur_file = seg.file_off + off;
            size_t rem = seg.len - off;
            size_t chunk = rem;
            if (rem > max_chunk) {
                uint64_t target_end = ((cur_file + max_chunk) & ~4095ULL);
                if (target_end <= cur_file) target_end = cur_file + max_chunk;
                chunk = (size_t)std::min<uint64_t>(rem, target_end - cur_file);
            }
            out.push_back({seg.fd, cur_file, chunk, seg.dst + off});
            off += chunk;
            tot += chunk;
        }
    }
    job->pieces = std::move(out);
    job->total_bytes = tot;
}

void VkIoCoord::submit_demand(const std::shared_ptr<ExpertIoJob> &job) {
    split_into_pieces(job);
    job->is_prefetch.store(false, std::memory_order_relaxed);
    if (job->pieces.empty()) {
        job->state.store((int)IoJobState::Done, std::memory_order_release);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < job->pieces.size(); i++) {
            demand_q_.push_back({job, i});
        }
    }
    cv_worker_.notify_one();
}

void VkIoCoord::submit_demand_batch(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs) {
    if (jobs.empty()) return;
    bool any_enqueued = false;
    for (const auto &job : jobs) {
        split_into_pieces(job);
        job->is_prefetch.store(false, std::memory_order_relaxed);
        if (job->pieces.empty()) {
            job->state.store((int)IoJobState::Done, std::memory_order_release);
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto &job : jobs) {
            if (job->pieces.empty()) continue;
            for (size_t i = 0; i < job->pieces.size(); i++) {
                demand_q_.push_back({job, i});
            }
            any_enqueued = true;
        }
    }
    if (any_enqueued) cv_worker_.notify_one();
}

void VkIoCoord::submit_prefetch(const std::shared_ptr<ExpertIoJob> &job) {
    split_into_pieces(job);
    job->is_prefetch.store(true, std::memory_order_relaxed);
    prefetch_jobs_submitted_.fetch_add(1, std::memory_order_relaxed);
    if (job->pieces.empty()) {
        job->state.store((int)IoJobState::Done, std::memory_order_release);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < job->pieces.size(); i++) {
            prefetch_q_.push_back({job, i});
        }
    }
    cv_worker_.notify_one();
}

void VkIoCoord::promote_to_demand(const std::shared_ptr<ExpertIoJob> &job) {
    if (!job) return;
    prefetch_jobs_hit_.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        job->is_prefetch.store(false, std::memory_order_relaxed);
        job->cancel_req.store(false, std::memory_order_relaxed);
        // Move any unsubmitted pieces of this job from prefetch_q_ to front of demand_q_
        if (!prefetch_q_.empty()) {
            std::deque<PendingPiece> keep;
            std::vector<PendingPiece> moved;
            for (auto &pp : prefetch_q_) {
                if (pp.job.get() == job.get()) moved.push_back(std::move(pp));
                else keep.push_back(std::move(pp));
            }
            prefetch_q_ = std::move(keep);
            for (auto it = moved.rbegin(); it != moved.rend(); ++it) {
                demand_q_.push_front(std::move(*it));
            }
        }
    }
    cv_worker_.notify_one();
}

void VkIoCoord::cancel_job(const std::shared_ptr<ExpertIoJob> &job) {
    if (!job) return;
    bool notify_done = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        int st = job->state.load(std::memory_order_acquire);
        if (st == (int)IoJobState::Done || st == (int)IoJobState::Failed || st == (int)IoJobState::Cancelled) {
            return;
        }
        job->cancel_req.store(true, std::memory_order_release);
        if (!prefetch_q_.empty()) {
            std::deque<PendingPiece> keep;
            for (auto &pp : prefetch_q_) {
                if (pp.job.get() != job.get()) keep.push_back(std::move(pp));
            }
            prefetch_q_ = std::move(keep);
        }
        if (job->inflight == 0) {
            job->state.store((int)IoJobState::Cancelled, std::memory_order_release);
            prefetch_jobs_cancelled_.fetch_add(1, std::memory_order_relaxed);
            notify_done = true;
        }
    }
    if (notify_done) cv_done_.notify_all();
}

void VkIoCoord::wait_jobs(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs) {
    if (jobs.empty()) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] {
        for (const auto &j : jobs) {
            int st = j->state.load(std::memory_order_acquire);
            if (st != (int)IoJobState::Done && st != (int)IoJobState::Failed) return false;
        }
        return true;
    });
    for (const auto &j : jobs) {
        if (j->state.load(std::memory_order_acquire) == (int)IoJobState::Failed) {
            throw std::runtime_error("VkIoCoord: expert O_DIRECT read failed errno=" + std::to_string(j->err));
        }
    }
}

int VkIoCoord::wait_any_done(const std::vector<std::shared_ptr<ExpertIoJob>> &jobs,
                             const std::vector<uint8_t> &launched) {
    if (jobs.empty()) return -1;
    auto find_ready = [&]() -> int {
        bool any_remaining = false;
        for (size_t i = 0; i < jobs.size(); i++) {
            if (launched[i]) continue;
            any_remaining = true;
            int st = jobs[i]->state.load(std::memory_order_acquire);
            if (st == (int)IoJobState::Failed) {
                throw std::runtime_error("VkIoCoord: expert O_DIRECT read failed errno=" +
                                         std::to_string(jobs[i]->err));
            }
            if (st == (int)IoJobState::Done) return (int)i;
        }
        return any_remaining ? -2 : -1;
    };
    int r = find_ready();
    if (r != -2) return r;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] {
        for (size_t i = 0; i < jobs.size(); i++) {
            if (launched[i]) continue;
            int st = jobs[i]->state.load(std::memory_order_acquire);
            if (st == (int)IoJobState::Done || st == (int)IoJobState::Failed) return true;
        }
        return false;
    });
    return find_ready();
}

void VkIoCoord::wait_quiesced(const std::shared_ptr<ExpertIoJob> &job) {
    if (!job) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return job->inflight == 0; });
}

IoCoordStats VkIoCoord::stats() const {
    IoCoordStats s;
    s.demand_bytes = demand_bytes_.load(std::memory_order_relaxed);
    s.prefetch_bytes = prefetch_bytes_.load(std::memory_order_relaxed);
    s.raw_cqe_bytes = raw_cqe_bytes_.load(std::memory_order_relaxed);
    s.prefetch_jobs_submitted = prefetch_jobs_submitted_.load(std::memory_order_relaxed);
    s.prefetch_jobs_hit = prefetch_jobs_hit_.load(std::memory_order_relaxed);
    s.prefetch_jobs_cancelled = prefetch_jobs_cancelled_.load(std::memory_order_relaxed);
    s.direct_zero_copy_pieces = direct_zero_copy_pieces_.load(std::memory_order_relaxed);
    s.direct_bounce_pieces = direct_bounce_pieces_.load(std::memory_order_relaxed);
    return s;
}

void VkIoCoord::reset_stats() {
    demand_bytes_.store(0, std::memory_order_relaxed);
    prefetch_bytes_.store(0, std::memory_order_relaxed);
    raw_cqe_bytes_.store(0, std::memory_order_relaxed);
    prefetch_jobs_submitted_.store(0, std::memory_order_relaxed);
    prefetch_jobs_hit_.store(0, std::memory_order_relaxed);
    prefetch_jobs_cancelled_.store(0, std::memory_order_relaxed);
    direct_zero_copy_pieces_.store(0, std::memory_order_relaxed);
    direct_bounce_pieces_.store(0, std::memory_order_relaxed);
}

void VkIoCoord::worker_loop() {
    struct io_uring ring{};
    int qrc = io_uring_queue_init(256, &ring, 0);
    {
        std::lock_guard<std::mutex> lk(mu_);
        init_err_ = (qrc < 0) ? -qrc : 0;
        init_done_ = true;
        if (qrc < 0) running_ = false;
    }
    cv_done_.notify_all();
    if (qrc < 0) return;

    unsigned total_inflight = 0;
    unsigned demand_inflight = 0;

    while (true) {
        // 1. Acquire work under lock
        std::vector<unsigned> to_submit;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (total_inflight == 0 && demand_q_.empty() && prefetch_q_.empty()) {
                if (stop_req_) break;
                cv_worker_.wait(lk, [&] {
                    return stop_req_ || !demand_q_.empty() || !prefetch_q_.empty();
                });
                if (stop_req_ && demand_q_.empty() && prefetch_q_.empty()) break;
            }

            while (total_inflight < kQueueDepth) {
                // Find a free bounce slot BEFORE popping from demand_q_/prefetch_q_!
                unsigned sidx = kBounceSlots;
                for (unsigned i = 0; i < kBounceSlots; i++) {
                    if (!slots_[i].busy) {
                        sidx = i;
                        break;
                    }
                }
                if (sidx == kBounceSlots) break;

                PendingPiece pp;
                bool is_pf = false;
                bool got = false;

                while (!demand_q_.empty()) {
                    pp = std::move(demand_q_.front());
                    demand_q_.pop_front();
                    if (pp.job->failed_req ||
                        pp.job->state.load(std::memory_order_relaxed) == (int)IoJobState::Failed) continue;
                    got = true;
                    is_pf = false;
                    break;
                }
                // Strict priority: only pop prefetch when NO demand pieces are waiting or in flight,
                // and cap speculative in-flight depth to kMaxPrefetchInflight so cancelled prefetches
                // cannot clog the NVMe queue ahead of upcoming demand reads.
                if (!got && demand_inflight == 0 && total_inflight < kMaxPrefetchInflight) {
                    while (!prefetch_q_.empty()) {
                        pp = std::move(prefetch_q_.front());
                        prefetch_q_.pop_front();
                        if (pp.job->cancel_req.load(std::memory_order_acquire) || pp.job->failed_req ||
                            pp.job->state.load(std::memory_order_relaxed) == (int)IoJobState::Failed) {
                            if (pp.job->inflight == 0 && !pp.job->failed_req &&
                                pp.job->state.load(std::memory_order_relaxed) != (int)IoJobState::Cancelled) {
                                pp.job->state.store((int)IoJobState::Cancelled, std::memory_order_release);
                                prefetch_jobs_cancelled_.fetch_add(1, std::memory_order_relaxed);
                                cv_done_.notify_all();
                            }
                            continue;
                        }
                        got = true;
                        is_pf = true;
                        break;
                    }
                }
                if (!got) break;

                const IoPiece &pc = pp.job->pieces[pp.piece_idx];
                uint64_t aoff = pc.file_off & ~4095ULL;
                size_t lead = (size_t)(pc.file_off - aoff);
                size_t alen = align_up(lead + pc.len, 4096);
                // Default OFF on Borealis (VK_EXT_external_memory_host userptr pages trigger
                // mmu_notifier/IOMMU pin overhead during O_DIRECT+dm-crypt; cached bounce +
                // parallel lock-free memcpy is ~30% faster!). Override with STBL_VK_DIRECT_IO=1.
                static const bool allow_direct = []() {
                    const char *v = std::getenv("STBL_VK_DIRECT_IO");
                    return (v && v[0] && std::atoi(v) != 0);
                }();
                bool can_direct = allow_direct && (lead == 0 && (pc.len % 4096) == 0 && ((uintptr_t)pc.dst % 4096) == 0);

                BounceSlot &bs = slots_[sidx];
                bs.busy = true;
                bs.job = pp.job;
                bs.piece_idx = pp.piece_idx;
                bs.dst = pc.dst;
                bs.lead = lead;
                bs.copy_len = pc.len;
                bs.aligned_len = alen;
                bs.direct = can_direct;
                bs.was_prefetch = is_pf;

                pp.job->submitted++;
                pp.job->inflight++;
                int st = pp.job->state.load(std::memory_order_relaxed);
                if (st == (int)IoJobState::Queued) {
                    pp.job->state.store((int)IoJobState::Reading, std::memory_order_release);
                }
                total_inflight++;
                if (!is_pf) demand_inflight++;

                struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
                if (!sqe) {
                    // Flush ring if SQ is transiently full under burst submission
                    io_uring_submit(&ring);
                    sqe = io_uring_get_sqe(&ring);
                }
                uint8_t *rbuf = can_direct ? pc.dst : bs.buf;
                io_uring_prep_read(sqe, pc.fd, rbuf, (unsigned)alen, aoff);
                io_uring_sqe_set_data64(sqe, (uint64_t)sidx);
                to_submit.push_back(sidx);
            }
        }

        if (!to_submit.empty()) {
            io_uring_submit(&ring);
        }

        if (total_inflight == 0) {
            std::unique_lock<std::mutex> lk(mu_);
            bool any_free = false;
            for (unsigned i = 0; i < kBounceSlots; i++) {
                if (!slots_[i].busy) { any_free = true; break; }
            }
            if (!any_free && !stop_req_) {
                cv_worker_.wait(lk, [&] {
                    if (stop_req_) return true;
                    for (unsigned i = 0; i < kBounceSlots; i++) if (!slots_[i].busy) return true;
                    return false;
                });
            }
            continue;
        }

        // 2. Wait for >= 1 completion (non-blocking peek first if more work may arrive, else wait)
        struct io_uring_cqe *cqe = nullptr;
        int wret = io_uring_wait_cqe(&ring, &cqe);
        if (wret < 0) continue;

        bool any_job_finished = false;
        unsigned copy_pushed = 0;
        unsigned seen = 0, head = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            io_uring_for_each_cqe(&ring, head, cqe) {
                seen++;
                unsigned sidx = (unsigned)io_uring_cqe_get_data64(cqe);
                BounceSlot &bs = slots_[sidx];
                int res = cqe->res;

                total_inflight--;
                if (!bs.was_prefetch) demand_inflight--;

                if (res >= 0) {
                    raw_cqe_bytes_.fetch_add((uint64_t)res, std::memory_order_relaxed);
                }
                if (res >= 0 && (size_t)res >= bs.lead + bs.copy_len) {
                    if (!bs.direct) {
                        direct_bounce_pieces_.fetch_add(1, std::memory_order_relaxed);
                        if (!bs.job->cancel_req.load(std::memory_order_acquire) && !bs.job->failed_req) {
                            // Hand off lock-free memcpy to parallel copy pool; keep bs.busy & job->inflight held!
                            copy_q_.push_back(sidx);
                            copy_pushed++;
                            continue;
                        }
                    } else {
                        direct_zero_copy_pieces_.fetch_add(1, std::memory_order_relaxed);
                    }
                    auto job = std::move(bs.job);
                    if (bs.was_prefetch && job->is_prefetch.load(std::memory_order_relaxed)) {
                        prefetch_bytes_.fetch_add(bs.copy_len, std::memory_order_relaxed);
                    } else {
                        demand_bytes_.fetch_add(bs.copy_len, std::memory_order_relaxed);
                    }
                    job->completed++;
                    job->inflight--;
                    bs.busy = false;
                    if (job->failed_req) {
                        if (job->inflight == 0) {
                            job->state.store((int)IoJobState::Failed, std::memory_order_release);
                            any_job_finished = true;
                        }
                    } else if (job->cancel_req.load(std::memory_order_acquire)) {
                        if (job->inflight == 0) {
                            job->state.store((int)IoJobState::Cancelled, std::memory_order_release);
                            prefetch_jobs_cancelled_.fetch_add(1, std::memory_order_relaxed);
                            any_job_finished = true;
                        }
                    } else if (job->completed == (int)job->pieces.size()) {
                        job->state.store((int)IoJobState::Done, std::memory_order_release);
                        any_job_finished = true;
                    }
                } else {
                    auto job = std::move(bs.job);
                    if (job->err == 0) job->err = (res < 0) ? -res : EIO;
                    job->failed_req = true;
                    job->inflight--;
                    bs.busy = false;
                    if (job->inflight == 0) {
                        job->state.store((int)IoJobState::Failed, std::memory_order_release);
                        any_job_finished = true;
                    }
                }
            }
            io_uring_cq_advance(&ring, seen);
        }

        if (copy_pushed > 0) {
            if (copy_pushed == 1) cv_copy_.notify_one();
            else cv_copy_.notify_all();
        }
        if (any_job_finished) {
            cv_done_.notify_all();
        }
    }

    io_uring_queue_exit(&ring);
}

void VkIoCoord::copy_loop() {
    while (true) {
        unsigned sidx = kBounceSlots;
        uint8_t *dst = nullptr;
        const uint8_t *src = nullptr;
        size_t len = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_copy_.wait(lk, [&] { return stop_copy_ || !copy_q_.empty(); });
            if (stop_copy_ && copy_q_.empty()) break;
            sidx = copy_q_.front();
            copy_q_.pop_front();
            BounceSlot &bs = slots_[sidx];
            dst = bs.dst;
            src = bs.buf + bs.lead;
            len = bs.copy_len;
        }

        // Lock-free parallel memcpy from L2-warm bounce page to VkExpertPool!
        std::memcpy(dst, src, len);

        bool any_job_finished = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            BounceSlot &bs = slots_[sidx];
            auto job = std::move(bs.job);
            if (bs.was_prefetch && job->is_prefetch.load(std::memory_order_relaxed)) {
                prefetch_bytes_.fetch_add(bs.copy_len, std::memory_order_relaxed);
            } else {
                demand_bytes_.fetch_add(bs.copy_len, std::memory_order_relaxed);
            }
            job->completed++;
            job->inflight--;
            bs.busy = false;

            if (job->failed_req) {
                if (job->inflight == 0) {
                    job->state.store((int)IoJobState::Failed, std::memory_order_release);
                    any_job_finished = true;
                }
            } else if (job->cancel_req.load(std::memory_order_acquire)) {
                if (job->inflight == 0) {
                    job->state.store((int)IoJobState::Cancelled, std::memory_order_release);
                    prefetch_jobs_cancelled_.fetch_add(1, std::memory_order_relaxed);
                    any_job_finished = true;
                }
            } else if (job->completed == (int)job->pieces.size()) {
                job->state.store((int)IoJobState::Done, std::memory_order_release);
                any_job_finished = true;
            }
        }
        cv_worker_.notify_one();
        if (any_job_finished) {
            cv_done_.notify_all();
        }
    }
}

}  // namespace stbl_vk
