#include "posix_files.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

namespace stbl::metal::cache {

namespace {

std::string base_name(const std::string &path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

}  // namespace

PosixFiles::~PosixFiles() { close(); }

void PosixFiles::close() {
    for (int fd : fds_)
        if (fd >= 0) ::close(fd);
    fds_.clear();
    names_.clear();
}

bool PosixFiles::open(const std::vector<std::string> &paths, bool uncached, std::string &error) {
    close();
    for (const std::string &path : paths) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            error = "cannot open " + base_name(path) + ": " + strerror(errno);
            close();
            return false;
        }
        fds_.push_back(fd);
        names_.push_back(base_name(path));
#if defined(__APPLE__)
        if (uncached && (fcntl(fd, F_NOCACHE, 1) != 0 || fcntl(fd, F_RDAHEAD, 0) != 0)) {
            error = "cannot turn off caching for " + base_name(path) + ": " + strerror(errno);
            close();
            return false;
        }
#else
        (void)uncached;
#endif
    }
    return true;
}

int64_t PosixFiles::read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) {
    if (file >= fds_.size()) {
        error = "file " + std::to_string(file) + " is not open";
        return -1;
    }
    for (;;) {
        const ssize_t n = ::pread(fds_[file], dst, bytes, static_cast<off_t>(offset));
        if (n >= 0) return n;
        if (errno == EINTR) continue;
        error = strerror(errno);
        return -1;
    }
}

std::string PosixFiles::name(uint32_t file) const {
    return file < names_.size() ? names_[file] : "file " + std::to_string(file);
}

}  // namespace stbl::metal::cache
