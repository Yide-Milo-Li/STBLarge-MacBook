#pragma once

// The expert cache's byte source over files: one pread per call, from any thread. With `uncached`
// on macOS the reads bypass the buffer cache (F_NOCACHE) with read-ahead off (F_RDAHEAD 0), the
// setting the Phase 0 baseline measured for streaming expert slots; elsewhere the flag does
// nothing, so the host tests run the same code on Linux.

#include <string>
#include <vector>

#include "expert_cache.h"

namespace stbl::metal::cache {

class PosixFiles final : public ByteSource {
public:
    PosixFiles() = default;
    ~PosixFiles() override;

    PosixFiles(const PosixFiles &) = delete;
    PosixFiles &operator=(const PosixFiles &) = delete;

    // Opens every path read-only; file i of the catalog is paths[i]. On failure nothing stays open.
    bool open(const std::vector<std::string> &paths, bool uncached, std::string &error);
    void close();

    int64_t read_at(uint32_t file, uint64_t offset, uint8_t *dst, uint64_t bytes, std::string &error) override;
    std::string name(uint32_t file) const override;

private:
    std::vector<int> fds_;
    std::vector<std::string> names_;
};

}  // namespace stbl::metal::cache
