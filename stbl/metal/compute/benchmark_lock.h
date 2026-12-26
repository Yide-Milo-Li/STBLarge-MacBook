#pragma once

// Coordinate Metal measurements across builds, checkouts and working directories.
// Leave the inode in place. Closing the last descriptor also releases a crashed run.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace stbl::metal {

class BenchmarkLock {
    int fd_ = -1;

public:
    BenchmarkLock() = default;
    BenchmarkLock(const BenchmarkLock &) = delete;
    BenchmarkLock &operator=(const BenchmarkLock &) = delete;
    ~BenchmarkLock() { if (fd_ >= 0) close(fd_); }

    // Measurements fail fast. Checkpoint tests can share the machine with
    // each other and wait for a running measurement instead of failing a suite.
    enum class Use { Measurement, Checkpoint };
    bool acquire(Use use = Use::Measurement) {
        char path[96];
        snprintf(path, sizeof(path), "/tmp/stbl-metal-benchmark-%u.lock", static_cast<unsigned>(getuid()));
        fd_ = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
        if (fd_ < 0) {
            std::fprintf(stderr, "Cannot open Metal benchmark lock: %s\n", std::strerror(errno));
            return false;
        }
        struct stat info{};
        if (fstat(fd_, &info) || !S_ISREG(info.st_mode) || info.st_uid != getuid() || info.st_nlink != 1) {
            std::fprintf(stderr, "Unsafe Metal benchmark lock file\n");
            return false;
        }
        const int mode = use == Use::Measurement ? LOCK_EX | LOCK_NB : LOCK_SH;
        while (flock(fd_, mode) != 0) {
            if (errno == EINTR) continue;
            if (errno == EWOULDBLOCK)
                std::fprintf(stderr, "Metal benchmark busy: another benchmark or checkpoint test holds the lock\n");
            else
                std::fprintf(stderr, "Cannot acquire Metal benchmark lock: %s\n", std::strerror(errno));
            return false;
        }
        return true;
    }
};

}  // namespace stbl::metal
