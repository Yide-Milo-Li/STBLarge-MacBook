#include "vk_io_uring.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace stbl_vk {

static int run_uring_direct(int fd, uint64_t file_offset, uint8_t *dst, size_t total_bytes,
                            size_t piece_bytes, unsigned qd, size_t &out_read) {
    struct io_uring ring{};
    int rc = io_uring_queue_init(std::max(qd * 2u, 32u), &ring, 0);
    if (rc < 0) return -rc;

    size_t submitted = 0;
    unsigned inflight = 0;
    out_read = 0;
    int first_err = 0;

    while (out_read < total_bytes && first_err == 0) {
        while (inflight < qd && submitted < total_bytes) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            const size_t chunk = std::min(piece_bytes, total_bytes - submitted);
            io_uring_prep_read(sqe, fd, dst + submitted, (unsigned)chunk, file_offset + submitted);
            io_uring_sqe_set_data64(sqe, (uint64_t)chunk);
            submitted += chunk;
            inflight++;
        }
        int sret = io_uring_submit(&ring);
        if (sret < 0) {
            first_err = -sret;
            break;
        }
        struct io_uring_cqe *cqe = nullptr;
        int wret = io_uring_wait_cqe(&ring, &cqe);
        if (wret < 0) {
            first_err = -wret;
            break;
        }
        unsigned seen = 0;
        unsigned head = 0;
        io_uring_for_each_cqe(&ring, head, cqe) {
            seen++;
            inflight--;
            const size_t expected = (size_t)io_uring_cqe_get_data64(cqe);
            if (cqe->res < 0) {
                if (first_err == 0) first_err = -cqe->res;
            } else if ((size_t)cqe->res != expected) {
                if (first_err == 0) first_err = EIO;
            } else {
                out_read += (size_t)cqe->res;
            }
        }
        io_uring_cq_advance(&ring, seen);
    }

    // Drain any remaining inflight ops on error
    while (inflight > 0) {
        struct io_uring_cqe *cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
        inflight--;
        io_uring_cqe_seen(&ring, cqe);
    }

    io_uring_queue_exit(&ring);
    return first_err;
}

static int run_uring_staged(int fd, uint64_t file_offset, uint8_t *dst, size_t total_bytes,
                            size_t piece_bytes, unsigned qd, size_t &out_read) {
    struct io_uring ring{};
    int rc = io_uring_queue_init(std::max(qd * 2u, 32u), &ring, 0);
    if (rc < 0) return -rc;

    std::vector<uint8_t *> slots(qd, nullptr);
    std::vector<size_t> slot_off(qd, 0);
    std::vector<size_t> slot_len(qd, 0);
    std::vector<unsigned> free_slots;
    free_slots.reserve(qd);

    for (unsigned i = 0; i < qd; i++) {
        void *p = nullptr;
        if (posix_memalign(&p, 4096, piece_bytes) != 0 || !p) {
            for (unsigned j = 0; j < i; j++) std::free(slots[j]);
            io_uring_queue_exit(&ring);
            return ENOMEM;
        }
        slots[i] = (uint8_t *)p;
        free_slots.push_back(i);
    }

    size_t submitted = 0;
    unsigned inflight = 0;
    out_read = 0;
    int first_err = 0;

    while (out_read < total_bytes && first_err == 0) {
        while (!free_slots.empty() && submitted < total_bytes) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            unsigned s = free_slots.back();
            free_slots.pop_back();
            const size_t chunk = std::min(piece_bytes, total_bytes - submitted);
            slot_off[s] = submitted;
            slot_len[s] = chunk;
            io_uring_prep_read(sqe, fd, slots[s], (unsigned)chunk, file_offset + submitted);
            io_uring_sqe_set_data64(sqe, (uint64_t)s);
            submitted += chunk;
            inflight++;
        }
        int sret = io_uring_submit(&ring);
        if (sret < 0) {
            first_err = -sret;
            break;
        }
        struct io_uring_cqe *cqe = nullptr;
        int wret = io_uring_wait_cqe(&ring, &cqe);
        if (wret < 0) {
            first_err = -wret;
            break;
        }
        unsigned seen = 0;
        unsigned head = 0;
        io_uring_for_each_cqe(&ring, head, cqe) {
            seen++;
            inflight--;
            const unsigned s = (unsigned)io_uring_cqe_get_data64(cqe);
            if (cqe->res < 0) {
                if (first_err == 0) first_err = -cqe->res;
            } else if ((size_t)cqe->res != slot_len[s]) {
                if (first_err == 0) first_err = EIO;
            } else {
                std::memcpy(dst + slot_off[s], slots[s], slot_len[s]);
                out_read += slot_len[s];
            }
            free_slots.push_back(s);
        }
        io_uring_cq_advance(&ring, seen);
    }

    while (inflight > 0) {
        struct io_uring_cqe *cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) < 0) break;
        inflight--;
        io_uring_cqe_seen(&ring, cqe);
    }

    for (unsigned i = 0; i < qd; i++) std::free(slots[i]);
    io_uring_queue_exit(&ring);
    return first_err;
}

DirectReadResult uring_read_into_mapped(const std::string &file_path, uint64_t file_offset,
                                        void *dst_mapped, size_t total_bytes,
                                        size_t piece_bytes, unsigned qd) {
    DirectReadResult res{};
    if (!dst_mapped || total_bytes == 0 || (total_bytes % 4096) != 0 ||
        (file_offset % 4096) != 0 || ((uintptr_t)dst_mapped % 4096) != 0) {
        res.error = "O_DIRECT requires 4096-byte aligned pointer, offset, and length";
        return res;
    }

    int fd = ::open(file_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        res.error = std::string("open(O_DIRECT) failed: ") + std::strerror(errno);
        return res;
    }

    // Attempt 1: true zero-copy O_DIRECT straight into mapped VkBuffer
    auto t0 = std::chrono::steady_clock::now();
    size_t got = 0;
    int err = run_uring_direct(fd, file_offset, (uint8_t *)dst_mapped, total_bytes, piece_bytes, qd, got);
    auto t1 = std::chrono::steady_clock::now();

    if (err == 0 && got == total_bytes) {
        ::close(fd);
        res.ok = true;
        res.mode = DirectReadMode::DirectIntoMapped;
        res.first_direct_errno = 0;
        res.bytes_read = got;
        res.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        res.gib_per_s = (res.elapsed_s > 0.0) ? ((double)got / (1024.0 * 1024.0 * 1024.0)) / res.elapsed_s : 0.0;
        return res;
    }

    res.first_direct_errno = err;

    // Attempt 2: fallback O_DIRECT into page-aligned staging buffers + memcpy into mapped VkBuffer
    t0 = std::chrono::steady_clock::now();
    got = 0;
    err = run_uring_staged(fd, file_offset, (uint8_t *)dst_mapped, total_bytes, piece_bytes, qd, got);
    t1 = std::chrono::steady_clock::now();
    ::close(fd);

    if (err == 0 && got == total_bytes) {
        res.ok = true;
        res.mode = DirectReadMode::StagedMemcpy;
        res.bytes_read = got;
        res.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        res.gib_per_s = (res.elapsed_s > 0.0) ? ((double)got / (1024.0 * 1024.0 * 1024.0)) / res.elapsed_s : 0.0;
        return res;
    }

    res.error = std::string("io_uring read failed (direct_errno=") + std::to_string(res.first_direct_errno) +
                ", staged_errno=" + std::to_string(err) + ")";
    return res;
}

}  // namespace stbl_vk
