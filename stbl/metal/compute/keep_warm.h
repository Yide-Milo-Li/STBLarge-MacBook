#pragma once

// Keeps the GPU from powering down while the CPU waits for something else. On an M5 Pro a
// submission starts about 80 us after its commit, but 490 to 730 us after it once the GPU had no
// work for more than about 1.5 ms. Objective-C++ only.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

#include "metal/compute/host_clock.h"

namespace stbl::metal::compute {

// While it is on, a thread of its own commits a filler of about 2 us each time the GPU had no work
// for a while. At most one filler is in flight, so a real submission waits for one at most.
// Fillers touch only a buffer of their own. The first error ends them for good.
class KeepWarm {
public:
    struct Stats {
        uint64_t spans = 0, fillers = 0;  // spans: the times it was turned on
        double gpu = 0.0, cpu = 0.0;      // seconds, the CPU time of the thread only
        bool failed = false;
    };

    // Throws std::system_error when the thread cannot start.
    KeepWarm(id<MTLDevice> device, id<MTLCommandQueue> queue) : queue_(queue) {
        @autoreleasepool {
            NSError *error = nil;
            MTLCompileOptions *compile = [MTLCompileOptions new];
            compile.languageVersion = MTLLanguageVersion3_2;
            id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:compile error:&error];
            id<MTLFunction> function = library ? [library newFunctionWithName:@"keep_warm"] : nil;
            if (function) pso_ = [device newComputePipelineStateWithFunction:function error:&error];
            out_ = [device newBufferWithLength:kThreads * sizeof(float) options:MTLResourceStorageModeShared];
            if (!queue_ || !pso_ || !out_) {
                fail(error ? error.localizedDescription.UTF8String : "cannot create the filler");
                return;
            }
        }
        thread_ = std::thread([this] { run(); });
    }
    ~KeepWarm() { stop(); }

    KeepWarm(const KeepWarm &) = delete;
    KeepWarm &operator=(const KeepWarm &) = delete;

    // `last_end` is the GPUEndTime of the last real submission, or zero. Once set(false) has
    // returned, no filler is committed until the next set(true).
    void set(bool on, double last_end = 0.0) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            on_ = on && !stats_.failed;
            if (!on_) return;
            ++stats_.spans;
            last_end_ = std::max(last_end_, last_end);
            expires_ = host_seconds() + kLongest;
        }
        cv_.notify_one();
    }

    // running() before the commit of a batch that set(true) has to wait for, ended() from its
    // completion handler, with its GPUEndTime.
    void running() {
        std::lock_guard<std::mutex> lock(mu_);
        ++running_;
    }
    void ended(double end) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            --running_;
            last_end_ = std::max(last_end_, end);
        }
        cv_.notify_one();
    }

    // Returns with nothing in flight.
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }

private:
    static constexpr NSUInteger kThreads = 32;
    static constexpr double kIdle = 100e-6;  // without GPU work, before a filler is committed
    // An expert read takes milliseconds. A caller that never turns it off again, after an
    // exception for example, must not keep the GPU busy forever.
    static constexpr double kLongest = 0.1;
    static constexpr const char *kSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void keep_warm(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = float(i); }
)";

    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_ = nil;
    id<MTLBuffer> out_ = nil;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool on_ = false, stop_ = false;
    uint32_t running_ = 0;
    double last_end_ = 0.0, expires_ = 0.0;
    Stats stats_;
    std::thread thread_;

    void run() {
        for (;;) {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = encode();
                if (!cmd) return fail("no command buffer");
                if (!commit_when_due(cmd)) return;
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil)
                    return fail(cmd.error ? cmd.error.localizedDescription.UTF8String : "the command buffer failed");
                const double took = cmd.GPUEndTime - cmd.GPUStartTime;
                std::lock_guard<std::mutex> lock(mu_);
                last_end_ = std::max(last_end_, static_cast<double>(cmd.GPUEndTime));
                ++stats_.fillers;
                stats_.gpu += took;
                stats_.cpu = static_cast<double>(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)) * 1e-9;
            }
        }
    }

    id<MTLCommandBuffer> encode() {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return nil;
        [enc setComputePipelineState:pso_];
        [enc setBuffer:out_ offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
        [enc endEncoding];
        return cmd;
    }

    // Returns false when it is time to stop.
    bool commit_when_due(id<MTLCommandBuffer> cmd) {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            if (stop_) return false;
            const double now = host_seconds(), due = last_end_ + kIdle;
            if (now >= expires_) on_ = false;
            if (!on_ || running_) cv_.wait(lock);
            else if (now < due) cv_.wait_for(lock, std::chrono::duration<double>(due - now));
            else break;
        }
        // Under the lock, which set(false) needs as well.
        [cmd commit];
        return true;
    }

    void fail(const char *why) {
        fprintf(stderr, "[metal-warm] off: %s\n", why ? why : "unknown");
        std::lock_guard<std::mutex> lock(mu_);
        on_ = false;
        stats_.failed = true;
    }
};

}  // namespace stbl::metal::compute
