#pragma once

#include <stdint.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace stbl::models::qwen4_moe::metal {

// job(0) .. job(count - 1) on a few threads. False if one of them failed, and no other starts after that.
inline bool run_jobs(uint32_t count, const std::function<bool(uint32_t)> &job) {
    if (!count) return true;
    std::atomic<uint32_t> next{0};
    std::atomic<bool> ok{true};
    const auto work = [&] {
        for (uint32_t i; ok && (i = next++) < count;)
            if (!job(i)) ok = false;
    };
    std::vector<std::thread> threads(std::min(count, std::clamp(std::thread::hardware_concurrency(), 1u, 8u)) - 1);
    for (auto &t : threads) t = std::thread(work);
    work();
    for (auto &t : threads) t.join();
    return ok;
}

}  // namespace stbl::models::qwen4_moe::metal
