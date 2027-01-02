// What a decode would save if the GPU went from layer to layer without waiting for the CPU.
//
//   bench_chain KERNELS CHAIN ROUTING [--rounds N] [--gpu-ms T] [--json FILE]
//
// The arguments are kernels.metal, bench_chain.metal and kernels_qwen4_routing.metal. Needs no checkpoint: the experts are made up,
// with 3% exceptions like the real ones. A batch stands for a layer of a decode of one position: eight experts from a pool of 128
// slots, then 29 dense matrices one after the other, of a size that makes the batch take --gpu-ms (1 ms) on the GPU.
//
// Chains of eight batches, each of which needs the one before:
//   wait     today: encode, commit, wait, and again
//   split    the dense part is encoded while the GPU runs the batch before, and committed behind the experts as a second buffer
//   params   the whole batch is encoded then, and the CPU writes the slots into a buffer before it commits
//   event    the batch is also committed then, and waits for a shared event that the CPU signals
//   queued   all eight are committed at once, as they are in wait: the least that a chain can cost
//   ahead N  N batches are committed ahead. Each ends with a kernel that gives the next one its slots and its grids (bench_chain.metal)
// Every chain must give the bytes of the first wait chain, so an arm that runs a batch too early or with old slots fails.
//
// Then: what a batch costs that has to do nothing because an expert was missing, what such a miss adds to the two round trips of
// today, what an expert costs whose slot comes from a buffer, what the router costs on the GPU, and what encoding costs the CPU.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/f11_format.h"
#include "f11_fixtures.h"
#include "metal/compute/benchmark_lock.h"
#include "metal/compute/host_clock.h"
#include "routing_exp.h"

namespace fixtures = stbl::metal::compute::fixtures;
namespace routing_exp = stbl::models::qwen4_moe::metal::routing_exp;
using stbl::metal::compute::host_seconds;

namespace {

constexpr uint32_t kBatches = 8, kExperts = 8, kDense = 29, kSlots = 128, kHidden = 2048;
constexpr uint32_t kMissing = UINT32_MAX;
constexpr uint64_t kGateOut = kExperts * 2048, kDownOut = kExperts * 4096, kBatchOut = 65536;  // bytes, the rest is for the dense part

// GemvF11ViewParams and GemvBf16ViewParams of kernels.metal.
struct GemvParams {
    uint64_t w, exc, x, y16, y32, exc_base, path;
    uint32_t rows, k, flags, reserved;
};
static_assert(sizeof(GemvParams) == 72, "GemvF11ViewParams layout");
constexpr uint64_t kParamsStride = 96;
struct DenseParams {
    uint64_t w, x, y16, y32;
    uint32_t rows, k, flags, reserved;
};
static_assert(sizeof(DenseParams) == 48, "GemvBf16ViewParams layout");

// As in bench_chain.metal.
struct SlotEntry {
    uint64_t exc[2], exc_base[2];
};
struct NextParams {
    uint64_t slot_bytes, gate_up_bytes, out;
    uint32_t experts, groups[4], pad;
};
static_assert(sizeof(NextParams) == 48, "NextParams layout");
struct RoutingParams {
    uint32_t columns, experts, k;
};

void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

std::string text_of(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    check(in.good() && !text.str().empty(), "cannot read " + path);
    return text.str();
}

double quantile(std::vector<double> v, double q) {
    check(!v.empty(), "no samples");
    std::sort(v.begin(), v.end());
    const double at = q * static_cast<double>(v.size() - 1);
    const size_t i = static_cast<size_t>(at);
    return v[i] + (at - static_cast<double>(i)) * (v[std::min(i + 1, v.size() - 1)] - v[i]);
}

// Where the arguments of the experts come from, whether the grids come from a buffer, and whether the batch prepares the next one.
struct Form {
    bool bound = false, indirect = false, next = false;
};
constexpr Form kToday{}, kBound{true, false, false}, kChained{true, true, true};
enum Part : uint32_t { kExpertsPart = 1, kDensePart = 2, kWhole = 3 };
enum Grid : uint32_t { kGateUpGrid, kDownGrid, kDenseGrid, kNextGrid, kGrids };

// Microseconds a batch. gap: from the end of a command buffer to the start of the next one on the GPU. lag: from the end on the
// GPU until the CPU has noticed.
struct Sample {
    double wall = 0, gpu = 0, gap = 0, lag = 0, encode = 0, commit = 0;
};

// Sets only what changed since the last dispatch, like the dispatcher of the engine.
struct Encoder {
    id<MTLComputeCommandEncoder> enc;
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> buf[8] = {};
    NSUInteger off[8] = {};

    explicit Encoder(id<MTLCommandBuffer> cmd) : enc([cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]) {
        check(enc != nil, "no compute encoder");
    }
    void pipeline(id<MTLComputePipelineState> next) {
        if (pso != next) pso = next, [enc setComputePipelineState:next];
    }
    void buffer(NSUInteger i, id<MTLBuffer> b, NSUInteger offset = 0) {
        if (buf[i] == b && off[i] == offset) return;
        buf[i] = b, off[i] = offset;
        [enc setBuffer:b offset:offset atIndex:i];
    }
    void bytes(NSUInteger i, const void *p, NSUInteger n) {
        buf[i] = nil;
        [enc setBytes:p length:n atIndex:i];
    }
    void dispatch(NSUInteger groups, NSUInteger threads) {
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void barrier() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    void end() {
        [enc endEncoding];
        enc = nil;
    }
    // Metal wants the end of an encoder before its release, also after an error.
    ~Encoder() {
        if (enc) [enc endEncoding];
    }
    Encoder(const Encoder &) = delete;
    Encoder &operator=(const Encoder &) = delete;
};

class Bench {
public:
    Bench(const std::string &kernels, const std::string &chain, const std::string &routing) {
        device_ = MTLCreateSystemDefaultDevice();
        check(device_ != nil, "no Metal device");
        queue_ = [device_ newCommandQueue];
        event_ = [device_ newSharedEvent];
        check(queue_ != nil && event_ != nil, "no command queue or shared event");
        const auto views = library(kernels), own = library(chain), router = library(routing);
        // The pair that the engine uses on the M5 Pro, and its plain kernel for a dense matrix.
        gate_up_ = pipeline(views, @"gemv_f11_k_dec4w_s0_view");
        down_ = pipeline(views, @"gemv_f11_k_dec4b_s0_view");
        dense_ = pipeline(views, @"gemv_bf16_k_view");
        next_ = pipeline(own, @"chain_next");
        exit_ = pipeline(own, @"chain_exit");
        rows_kernel_ = pipeline(router, @"qw_route_rows");
        union_kernel_ = pipeline(router, @"qw_route_union");
        fill();
    }

    std::string name() const { return device_.name.UTF8String; }
    uint32_t dense_rows() const { return dense_rows_; }

    // Chooses the rows of a dense matrix so that a batch takes `us` on the GPU.
    void calibrate(double us) {
        const auto gpu_us = [&](uint32_t parts) {
            std::vector<double> v;
            for (uint32_t i = 0; i < 48; ++i) {
                @autoreleasepool {
                    prepare(i);
                    id<MTLCommandBuffer> cmd = encode(i % kBatches, parts, kToday);
                    [cmd commit];
                    finish(cmd);
                    if (i >= 16) v.push_back((cmd.GPUEndTime - cmd.GPUStartTime) * 1e6);
                }
            }
            return quantile(v, 0.5);
        };
        gpu_us(kWhole);  // the clock of the GPU goes up first
        experts_us_ = gpu_us(kExpertsPart);
        for (int i = 0; i < 2; ++i) {
            const double dense = std::max(1.0, gpu_us(kWhole) - experts_us_);
            const double rows = dense_rows_ * std::max(0.0, us - experts_us_) / dense;
            dense_rows_ = static_cast<uint32_t>(std::clamp(rows, 64.0, 8192.0)) / 16 * 16;
        }
        batch_us_ = gpu_us(kWhole);
    }
    double experts_us() const { return experts_us_; }
    double batch_us() const { return batch_us_; }

    // `depth` batches are committed ahead of the one the CPU waits for.
    Sample rolling(uint32_t depth, const Form &form) {
        Sample s;
        std::array<id<MTLCommandBuffer>, kBatches> cmd;
        const auto make = [&](uint32_t b) {
            const double t = host_seconds();
            cmd[b] = encode(b, kWhole, form);
            s.encode += host_seconds() - t;
        };
        if (depth > 1) make(0);  // while the GPU ran what was before the chain
        const double start = host_seconds();
        uint32_t sent = 0;
        for (uint32_t b = 0; b < kBatches; ++b) {
            for (; sent < kBatches && sent < b + depth; ++sent) {
                if (sent || depth == 1) make(sent);
                commit(cmd[sent], s);
            }
            s.lag += finish(cmd[b]);
        }
        s.wall = host_seconds() - start;
        for (uint32_t b = 0; b < kBatches; ++b) {
            s.gpu += cmd[b].GPUEndTime - cmd[b].GPUStartTime;
            if (b) s.gap += cmd[b].GPUStartTime - cmd[b - 1].GPUEndTime;
        }
        return per_batch(s, kBatches - 1);
    }

    Sample split() {
        Sample s;
        id<MTLCommandBuffer> dense = encode(0, kDensePart, kToday);
        const double start = host_seconds();
        for (uint32_t b = 0; b < kBatches; ++b) {
            double t = host_seconds();
            id<MTLCommandBuffer> experts = encode(b, kExpertsPart, kToday), behind = dense;
            s.encode += host_seconds() - t;
            commit(experts, s);
            commit(behind, s);
            t = host_seconds();
            if (b + 1 < kBatches) dense = encode(b + 1, kDensePart, kToday);
            s.encode += host_seconds() - t;
            s.lag += finish(behind);
            finish(experts);
            s.gpu += behind.GPUEndTime - behind.GPUStartTime + experts.GPUEndTime - experts.GPUStartTime;
            s.gap += behind.GPUStartTime - experts.GPUEndTime;
        }
        s.wall = host_seconds() - start;
        return per_batch(s, kBatches);
    }

    // The next batch is encoded while the GPU runs this one. With `event` it is committed then as well.
    Sample prepared(bool event) {
        Sample s;
        std::array<id<MTLCommandBuffer>, kBatches> cmd;
        const auto make = [&](uint32_t b) {
            const double t = host_seconds();
            cmd[b] = encode(b, kWhole, kBound, event ? signal_ + b + 1 : 0);
            s.encode += host_seconds() - t;
            if (event) commit(cmd[b], s);
        };
        try {
            make(0);
            const double start = host_seconds();
            for (uint32_t b = 0; b < kBatches; ++b) {
                write_params(b);
                if (event) event_.signaledValue = signal_ + b + 1;
                else commit(cmd[b], s);
                if (b + 1 < kBatches) make(b + 1);
                s.lag += finish(cmd[b]);
            }
            s.wall = host_seconds() - start;
        } catch (...) {
            // Nothing committed may be left waiting for a signal.
            event_.signaledValue = UINT64_MAX;
            throw;
        }
        if (event) signal_ += kBatches;
        for (uint32_t b = 0; b < kBatches; ++b) {
            s.gpu += cmd[b].GPUEndTime - cmd[b].GPUStartTime;
            if (b) s.gap += cmd[b].GPUStartTime - cmd[b - 1].GPUEndTime;
        }
        return per_batch(s, kBatches - 1);
    }

    // New slots for every batch of a chain, outputs that no batch wrote, and grids that make every batch but the first do nothing.
    void prepare(uint64_t seed) {
        std::mt19937_64 random(seed);
        auto *routes = static_cast<uint32_t *>(routes_.contents);
        std::array<uint32_t, kSlots> order;
        for (uint32_t i = 0; i < kSlots; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), random);
        for (uint32_t i = 0; i < kBatches * kExperts; ++i) routes[i] = order[i];
        memset(scratch_.contents, 0xee, kBatches * kBatchOut);
        memset(params_.contents, 0, params_.length);
        memset(grids_.contents, 0, grids_.length);
        write_params(0);
        write_grids(0);
    }

    // The outputs of the last chain. The first call for a seed keeps them, the next ones compare.
    void compare(uint64_t seed, const std::string &arm) {
        const auto *out = static_cast<const uint8_t *>(scratch_.contents);
        auto &want = outputs_[seed];
        if (want.empty()) {
            want.assign(out, out + kBatches * kBatchOut);
            for (uint32_t b = 0; b < kBatches; ++b) check(!untouched(b), arm + " left batch " + std::to_string(b) + " out");
        }
        check(!memcmp(want.data(), out, want.size()), arm + " does not give the outputs of wait");
    }

    // The time that each batch takes which an expert missing in the second batch turns into nothing, from the end of the first one.
    double skipped(bool grids) {
        static_cast<uint32_t *>(routes_.contents)[kExperts + 3] = kMissing;
        std::array<id<MTLCommandBuffer>, kBatches> cmd;
        for (uint32_t b = 0; b < kBatches; ++b) cmd[b] = b && !grids ? encode_exits() : encode(b, kWhole, kChained);
        for (const auto &c : cmd) [c commit];
        for (const auto &c : cmd) finish(c);
        for (uint32_t b = 1; b < kBatches; ++b) check(untouched(b), "a batch behind a miss wrote its output");
        return (cmd[kBatches - 1].GPUEndTime - cmd[0].GPUEndTime) * 1e6 / (kBatches - 1);
    }

    // Two batches, the second with an expert that the chain does not find, so that the CPU has to commit it. With `ahead`, seven
    // batches are committed behind the first one and do nothing. Otherwise as today. Microseconds for both.
    double takeover(bool ahead) {
        auto *routes = static_cast<uint32_t *>(routes_.contents);
        const uint32_t missing = std::exchange(routes[kExperts + 3], kMissing);
        std::array<id<MTLCommandBuffer>, kBatches> cmd;
        const uint32_t sent = ahead ? kBatches : 1;
        for (uint32_t b = 0; b < sent; ++b) cmd[b] = encode(b, kWhole, ahead ? kChained : kToday);
        const double start = host_seconds();
        for (uint32_t b = 0; b < sent; ++b) [cmd[b] commit];
        finish(cmd[0]);
        id<MTLCommandBuffer> again = encode(1, kWhole, kToday, 0, missing);
        [again commit];
        finish(again);
        const double wall = host_seconds() - start;
        for (uint32_t b = 1; b < sent; ++b) finish(cmd[b]);
        check(!untouched(1), "the batch after a miss did not run");
        return wall * 1e6;
    }

    // GPU microseconds for the experts of a batch. With `fresh` the kernel of a chain writes the arguments right before.
    double experts_only(const Form &form, bool fresh) {
        constexpr uint32_t n = 4;
        for (uint32_t b = 0; b < n; ++b) write_params(b), write_grids(b);
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        Encoder e(cmd);
        for (uint32_t b = 0; b < n; ++b) {
            if (fresh) encode_next(e, b, kToday);
            encode_experts(e, b, form, kMissing);
        }
        e.end();
        [cmd commit];
        finish(cmd);
        return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / n;
    }

    // Dense matrices, each followed by the router for `columns` positions, or by nothing if zero, so that its table is as cold as it
    // would be behind a layer. GPU microseconds for each.
    double router(uint32_t columns) {
        constexpr uint32_t n = 16;
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        Encoder e(cmd);
        for (uint32_t i = 0; i < n; ++i) {
            encode_dense(e, i % kBatches, i, kToday);
            if (!columns) continue;
            const RoutingParams p{columns, 256, kExperts};
            e.pipeline(rows_kernel_);
            e.buffer(0, logits_, i * 8 * 256 * 2);
            e.buffer(1, routed_);
            e.buffer(2, exp_);
            e.bytes(3, &p, sizeof p);
            e.dispatch(columns, 32);
            e.barrier();
            e.pipeline(union_kernel_);
            e.buffer(0, routed_);
            e.buffer(1, packet_);
            e.bytes(2, &p, sizeof p);
            e.dispatch(1, 1);
            e.barrier();
        }
        e.end();
        [cmd commit];
        finish(cmd);
        const uint32_t unique = *static_cast<const uint32_t *>(packet_.contents);
        check(!columns || (unique >= kExperts && unique <= columns * kExperts), "the router refused its logits");
        return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / n;
    }

    // CPU microseconds to make a command buffer of `dispatches` and encode it, right after a wait like in a decode. Nothing but the
    // calls of Metal, with a barrier for every other dispatch.
    double encoding(uint32_t dispatches, bool retained) {
        id<MTLCommandBuffer> before = encode(0, kExpertsPart, kToday);
        [before commit];
        finish(before);
        const double start = host_seconds();
        id<MTLCommandBuffer> cmd = retained ? [queue_ commandBuffer] : [queue_ commandBufferWithUnretainedReferences];
        Encoder e(cmd);
        for (uint32_t i = 0; i < dispatches; ++i) {
            if (i % 3) {
                const DenseParams p = dense_params(i % kBatches, i % kDense);
                e.pipeline(dense_);
                e.buffer(0, dense_weights_), e.buffer(1, input_), e.buffer(2, scratch_), e.buffer(3, spare_);
                e.bytes(4, &p, sizeof p);
                e.dispatch((p.rows + 15) / 16, 128);
            } else {
                const GemvParams p = expert(i % kBatches, i % kExperts, false, i % kSlots);
                e.pipeline(gate_up_);
                e.buffer(0, slots_), e.buffer(1, exceptions_), e.buffer(2, input_), e.buffer(3, scratch_), e.buffer(4, spare_), e.buffer(5, spare_);
                e.bytes(6, &p, sizeof p);
                e.dispatch(64, 128);
            }
            if (i % 2) e.barrier();
        }
        e.end();
        return (host_seconds() - start) * 1e6;
    }

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLSharedEvent> event_;
    uint64_t signal_ = 0;
    id<MTLComputePipelineState> gate_up_, down_, dense_, next_, exit_, rows_kernel_, union_kernel_;
    id<MTLBuffer> slots_, exceptions_, table_, dense_weights_, input_, scratch_, routes_, params_, grids_, spare_;
    id<MTLBuffer> logits_, routed_, packet_, exp_;
    uint64_t gate_up_bytes_ = 0, slot_bytes_ = 0;
    uint32_t dense_rows_ = 1024;
    double experts_us_ = 0, batch_us_ = 0;
    std::map<uint64_t, std::vector<uint8_t>> outputs_;

    id<MTLLibrary> library(const std::string &path) {
        // The options of the engine (dispatcher.mm).
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_2;
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:text_of(path).c_str()] options:options error:&error];
        check(lib != nil, path + ": " + (error ? error.localizedDescription.UTF8String : "does not compile"));
        return lib;
    }

    id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        check(fn != nil, std::string("no kernel ") + name.UTF8String);
        NSError *error = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&error];
        check(pso != nil, std::string(name.UTF8String) + ": " + (error ? error.localizedDescription.UTF8String : "no pipeline"));
        check(pso.threadExecutionWidth == 32, std::string(name.UTF8String) + " does not run in groups of 32 lanes");
        return pso;
    }

    id<MTLBuffer> buffer(uint64_t bytes) {
        id<MTLBuffer> b = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(b != nil, "cannot allocate " + std::to_string(bytes) + " bytes");
        return b;
    }

    // One expert with 3% exceptions in every slot, with a few other words in each, so that a wrong slot shows in the output.
    void fill() {
        gate_up_bytes_ = f11::expert_block_bytes(1024, 2048);
        slot_bytes_ = gate_up_bytes_ + f11::expert_block_bytes(2048, 512);
        check(slot_bytes_ == 4374528, "the size of a slot");
        std::vector<uint8_t> blocks(slot_bytes_), exceptions[2];
        const std::pair<int, int> shapes[] = {{1024, 2048}, {2048, 512}};
        for (int down = 0; down < 2; ++down) {
            const auto [rows, k] = shapes[down];
            std::vector<uint16_t> w(size_t(rows) * size_t(k));
            for (size_t i = 0; i < w.size(); ++i) {
                const uint64_t r = fixtures::mix64(i + (uint64_t(down) << 40));
                const bool exception = r % 100 < 3;
                w[i] = fixtures::bf16_with_exponent(r, exception ? fixtures::far_exponent(r) : fixtures::kFixtureBase + uint32_t((r >> 16) % 7));
            }
            check(f11::encode_k(w.data(), rows, k, blocks.data() + (down ? gate_up_bytes_ : 0), exceptions[down], 0), "cannot encode an expert");
        }
        // Room for the two words that a kernel reads from its cursor's word on.
        const uint64_t down_at = (exceptions[0].size() + 512) / 256 * 256, side = (down_at + exceptions[1].size() + 16384 + 512) / 16384 * 16384;
        slots_ = buffer(slot_bytes_ * kSlots), exceptions_ = buffer(side * kSlots), table_ = buffer(sizeof(SlotEntry) * kSlots);
        for (uint32_t s = 0; s < kSlots; ++s) {
            uint8_t *slot = static_cast<uint8_t *>(slots_.contents) + s * slot_bytes_;
            memcpy(slot, blocks.data(), slot_bytes_);
            SlotEntry &entry = static_cast<SlotEntry *>(table_.contents)[s];
            for (int down = 0; down < 2; ++down) {
                uint8_t *block = slot + (down ? gate_up_bytes_ : 0);
                // The sign and mantissa bytes at the start of the first 16 rows.
                const auto [rows, k] = shapes[down];
                for (uint32_t i = 0; i < 16 * 256; ++i) block[i / 256 * f11::row_bytes_k(k) + i % 256] ^= uint8_t(fixtures::mix64(s * 8192 + i));
                entry.exc[down] = s * side + (down ? down_at : 0);
                entry.exc_base[down] = 100000 * (s + 1);  // the records count from the start of the store's list
                check(f11::rebase_k(block, rows, k, entry.exc_base[down]), "cannot move a block");
                memcpy(static_cast<uint8_t *>(exceptions_.contents) + entry.exc[down], exceptions[down].data(), exceptions[down].size());
            }
        }
        // Finite words of both signs between 2^-7 and 2.
        std::mt19937_64 random(7);
        dense_weights_ = buffer(1 << 28), input_ = buffer(kHidden * 2);
        const id<MTLBuffer> finite[] = {dense_weights_, input_};
        for (const id<MTLBuffer> &b : finite) {
            auto *p = static_cast<uint64_t *>(b.contents);
            for (uint64_t i = 0; i < b.length / 8; ++i) p[i] = (random() & 0x83ff83ff83ff83ffull) | 0x3c003c003c003c00ull;
        }
        scratch_ = buffer(kBatches * kBatchOut), spare_ = buffer(65536), routes_ = buffer(kBatches * kExperts * 4);
        params_ = buffer(kBatches * kExperts * 2 * kParamsStride), grids_ = buffer(kBatches * kGrids * 12);
        logits_ = buffer(16 * 8 * 256 * 2), routed_ = buffer(4096), packet_ = buffer(4096), exp_ = buffer(uint64_t{routing_exp::words} * 4);
        check(routing_exp::build(static_cast<uint32_t *>(exp_.contents)), "the table of the router");
        std::normal_distribution<float> normal(0.0f, 2.5f);
        for (uint32_t i = 0; i < 16 * 8 * 256; ++i) {
            const float x = normal(random);
            uint32_t bits;
            memcpy(&bits, &x, 4);
            static_cast<uint16_t *>(logits_.contents)[i] = uint16_t(bits >> 16);
        }
    }

    bool untouched(uint32_t b) const {
        const auto *p = static_cast<const uint8_t *>(scratch_.contents) + b * kBatchOut;
        return std::all_of(p, p + kBatchOut, [](uint8_t v) { return v == 0xee; });
    }

    GemvParams expert(uint32_t b, uint32_t rank, bool down, uint32_t slot) const {
        check(slot < kSlots, "no slot for an expert");
        const SlotEntry &entry = static_cast<const SlotEntry *>(table_.contents)[slot];
        const uint64_t out = b * kBatchOut, gate_out = out + rank * 2048, down_out = out + kGateOut + rank * 4096;
        GemvParams p{};
        p.w = slot * slot_bytes_ + (down ? gate_up_bytes_ : 0);
        p.exc = entry.exc[down], p.exc_base = entry.exc_base[down];
        p.x = down ? gate_out : 0, p.y16 = down ? down_out : gate_out;
        p.rows = down ? 2048 : 1024, p.k = down ? 512 : 2048, p.flags = 1;
        return p;
    }

    DenseParams dense_params(uint32_t b, uint32_t i) const {
        const uint64_t bytes = uint64_t{dense_rows_} * kHidden * 2;
        return {((b * kDense + i) * bytes) % (dense_weights_.length - bytes) & ~uint64_t{15}, 0, b * kBatchOut + kGateOut + kDownOut, 0,
                dense_rows_, kHidden, 1, 0};
    }

    void write_params(uint32_t b) {
        const auto *routes = static_cast<const uint32_t *>(routes_.contents) + b * kExperts;
        for (uint32_t i = 0; i < 2 * kExperts; ++i) {
            const GemvParams p = expert(b, i % kExperts, i >= kExperts, routes[i % kExperts]);
            memcpy(static_cast<uint8_t *>(params_.contents) + params_at(b, i), &p, sizeof p);
        }
    }

    void write_grids(uint32_t b) {
        const auto groups = grids();
        for (uint32_t i = 0; i < kGrids; ++i) {
            const uint32_t grid[3] = {groups[i], 1, 1};
            memcpy(static_cast<uint8_t *>(grids_.contents) + (b * kGrids + i) * 12, grid, sizeof grid);
        }
    }

    static uint64_t params_at(uint32_t b, uint32_t i) { return (b * 2 * kExperts + i) * kParamsStride; }
    std::array<uint32_t, kGrids> grids() const { return {64, 128, (dense_rows_ + 15) / 16, 1}; }

    void dispatch(Encoder &e, uint32_t b, Grid grid, NSUInteger threads, const Form &form) {
        if (!form.indirect) return e.dispatch(grids()[grid], threads);
        [e.enc dispatchThreadgroupsWithIndirectBuffer:grids_
                                 indirectBufferOffset:(b * kGrids + grid) * 12
                                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    // `missing` takes the place of a slot that the routes do not have.
    void encode_experts(Encoder &e, uint32_t b, const Form &form, uint32_t missing) {
        const auto *routes = static_cast<const uint32_t *>(routes_.contents) + b * kExperts;
        for (uint32_t down = 0; down < 2; ++down) {
            e.pipeline(down ? down_ : gate_up_);
            e.buffer(0, slots_), e.buffer(1, exceptions_), e.buffer(2, down ? scratch_ : input_), e.buffer(3, scratch_), e.buffer(4, spare_), e.buffer(5, spare_);
            for (uint32_t i = 0; i < kExperts; ++i) {
                if (form.bound) {
                    e.buffer(6, params_, params_at(b, down * kExperts + i));
                } else {
                    const GemvParams p = expert(b, i, down, routes[i] == kMissing ? missing : routes[i]);
                    e.bytes(6, &p, sizeof p);
                }
                dispatch(e, b, down ? kDownGrid : kGateUpGrid, 128, form);
            }
            e.barrier();
        }
    }

    void encode_dense(Encoder &e, uint32_t b, uint32_t i, const Form &form) {
        const DenseParams p = dense_params(b, i);
        e.pipeline(dense_);
        e.buffer(0, dense_weights_), e.buffer(1, input_), e.buffer(2, scratch_), e.buffer(3, spare_);
        e.bytes(4, &p, sizeof p);
        dispatch(e, b, kDenseGrid, 128, form);
        e.barrier();
    }

    // Gives batch `to` its slots and grids.
    void encode_next(Encoder &e, uint32_t to, const Form &form) {
        const auto groups = grids();
        NextParams p{slot_bytes_, gate_up_bytes_, to * kBatchOut, kExperts, {groups[0], groups[1], groups[2], groups[3]}, 0};
        e.pipeline(next_);
        e.buffer(0, routes_, to * kExperts * 4), e.buffer(1, table_), e.buffer(2, params_, params_at(to, 0)), e.buffer(3, grids_, to * kGrids * 12);
        e.bytes(4, &p, sizeof p);
        dispatch(e, to ? to - 1 : 0, kNextGrid, 1, form);
        e.barrier();
    }

    id<MTLCommandBuffer> encode(uint32_t b, uint32_t parts, const Form &form, uint64_t signal = 0, uint32_t missing = kMissing) {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        check(cmd != nil, "no command buffer");
        if (signal) [cmd encodeWaitForEvent:event_ value:signal];
        Encoder e(cmd);
        if (parts & kExpertsPart) encode_experts(e, b, form, missing);
        for (uint32_t i = 0; i < kDense && (parts & kDensePart); ++i) encode_dense(e, b, i, form);
        if (form.next && b + 1 < kBatches) encode_next(e, b + 1, form);
        e.end();
        return cmd;
    }

    // As many dispatches, grids and barriers as a batch, of a kernel that finds its flag unset.
    id<MTLCommandBuffer> encode_exits() {
        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        Encoder e(cmd);
        e.pipeline(exit_);
        e.buffer(0, grids_, (kBatches * kGrids - 1) * 12), e.buffer(1, spare_);
        const auto groups = grids();
        for (uint32_t i = 0; i < 2 * kExperts + kDense; ++i) {
            e.dispatch(groups[i < kExperts ? kGateUpGrid : i < 2 * kExperts ? kDownGrid : kDenseGrid], 128);
            if (i % kExperts == kExperts - 1 || i >= 2 * kExperts) e.barrier();
        }
        e.end();
        return cmd;
    }

    static void commit(id<MTLCommandBuffer> cmd, Sample &s) {
        const double t = host_seconds();
        [cmd commit];
        s.commit += host_seconds() - t;
    }

    // Returns the seconds since the end on the GPU.
    static double finish(id<MTLCommandBuffer> cmd) {
        [cmd waitUntilCompleted];
        const double now = host_seconds();
        check(cmd.status == MTLCommandBufferStatusCompleted && cmd.error == nil,
              std::string("command buffer: ") + (cmd.error ? cmd.error.localizedDescription.UTF8String : "failed"));
        return now - cmd.GPUEndTime;
    }

    static Sample per_batch(Sample s, uint32_t gaps) {
        for (double *v : {&s.wall, &s.gpu, &s.lag, &s.encode, &s.commit}) *v *= 1e6 / kBatches;
        s.gap *= 1e6 / gaps;
        return s;
    }
};

struct Json {
    std::ostringstream text;
    void add(const std::string &name, const std::vector<double> &v) {
        text << (text.tellp() > 0 ? ",\n" : "") << "  \"" << name << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            char number[32];
            snprintf(number, sizeof number, "%s%.2f", i ? ", " : "", v[i]);
            text << number;
        }
        text << "]";
    }
};

void print(Json &json, const std::string &name, const std::vector<double> &v) {
    printf("%-28s %8.1f %8.1f %8.1f\n", name.c_str(), quantile(v, 0.1), quantile(v, 0.5), quantile(v, 0.9));
    json.add(name, v);
}

std::vector<double> minus(std::vector<double> a, const std::vector<double> &b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return a;
}

// Runs every arm once a round, in an order that changes, and returns the samples by arm.
template <class Run>
auto rounds_of(size_t arms, int rounds, int warmup, const Run &run) {
    std::vector<std::vector<decltype(run(size_t{0}, 0))>> out(arms);
    for (int r = -warmup; r < rounds; ++r) {
        for (size_t i = 0; i < arms; ++i) {
            const size_t turn = (i + size_t(r + warmup)) % arms, a = r % 2 ? arms - 1 - turn : turn;
            @autoreleasepool {
                const auto v = run(a, r + warmup);
                if (r >= 0) out[a].push_back(v);
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) try {
    check(argc >= 4, "expected kernels.metal, bench_chain.metal and kernels_qwen4_routing.metal");
    int rounds = 400;
    double gpu_ms = 1.0;
    std::string json_path;
    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            check(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--rounds") rounds = std::stoi(value());
        else if (arg == "--gpu-ms") gpu_ms = std::stod(value());
        else if (arg == "--json") json_path = value();
        else throw std::runtime_error("unknown argument " + arg);
    }
    check(rounds > 0 && gpu_ms > 0, "--rounds and --gpu-ms take positive numbers");
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire()) return 75;
    constexpr int warmup = 8;
    constexpr uint64_t kSeeds = 4;  // sets of slots that the chains take in turn

    Json json;
    @autoreleasepool {
        Bench bench(argv[1], argv[2], argv[3]);
        bench.calibrate(gpu_ms * 1e3);
        printf("device %s, a batch of %u dispatches takes %.0f us on the GPU, its experts alone %.0f us, dense matrices of %u x %u\n",
               bench.name().c_str(), 2 * kExperts + kDense, bench.batch_us(), bench.experts_us(), bench.dense_rows(), kHidden);

        struct Arm {
            const char *name;
            Sample (*run)(Bench &);
        };
        const Arm arms[] = {{"wait", [](Bench &b) { return b.rolling(1, kToday); }},
                            {"split", [](Bench &b) { return b.split(); }},
                            {"params", [](Bench &b) { return b.prepared(false); }},
                            {"event", [](Bench &b) { return b.prepared(true); }},
                            {"queued", [](Bench &b) { return b.rolling(kBatches, kToday); }},
                            {"ahead 2", [](Bench &b) { return b.rolling(2, kChained); }},
                            {"ahead 4", [](Bench &b) { return b.rolling(4, kChained); }},
                            {"ahead 8", [](Bench &b) { return b.rolling(kBatches, kChained); }}};
        for (uint64_t seed = 0; seed < kSeeds; ++seed) {
            bench.prepare(seed);
            arms[0].run(bench);
            bench.compare(seed, arms[0].name);
        }
        const auto chains = rounds_of(std::size(arms), rounds, warmup, [&](size_t a, int r) {
            const uint64_t seed = uint64_t(r) % kSeeds;
            bench.prepare(seed);
            const Sample s = arms[a].run(bench);
            bench.compare(seed, arms[a].name);
            return s;
        });
        const auto column = [&](size_t a, double Sample::*field) {
            std::vector<double> v;
            for (const Sample &s : chains[a]) v.push_back(s.*field);
            return v;
        };
        printf("\nChains of %u batches, median us a batch. saved: against wait in the same round, quartiles\n", kBatches);
        printf("%-10s %8s %8s %8s %8s %8s %8s   %s\n", "", "wall", "gpu", "gap", "lag", "encode", "commit", "saved");
        const std::pair<const char *, double Sample::*> fields[] = {{"wall", &Sample::wall}, {"gpu", &Sample::gpu}, {"gap", &Sample::gap},
                                                                    {"lag", &Sample::lag}, {"encode", &Sample::encode}, {"commit", &Sample::commit}};
        for (size_t a = 0; a < std::size(arms); ++a) {
            printf("%-10s", arms[a].name);
            for (const auto &[name, field] : fields) {
                printf(" %8.1f", quantile(column(a, field), 0.5));
                json.add(std::string(arms[a].name) + " " + name, column(a, field));
            }
            const auto saved = minus(column(0, &Sample::wall), column(a, &Sample::wall));
            printf("   %.1f %.1f %.1f\n", quantile(saved, 0.25), quantile(saved, 0.5), quantile(saved, 0.75));
        }

        printf("\nus%26s %8s %8s %8s\n", "", "p10", "p50", "p90");
        const auto stops = rounds_of(4, rounds, warmup, [&](size_t a, int r) {
            bench.prepare(uint64_t(r));
            return a < 2 ? bench.skipped(a == 0) : bench.takeover(a == 2);
        });
        print(json, "skipped batch, no grid", stops[0]);
        print(json, "skipped batch, early exit", stops[1]);
        print(json, "a miss in a chain, added", minus(stops[2], stops[3]));

        const auto experts = rounds_of(4, rounds, warmup, [&](size_t a, int r) {
            bench.prepare(uint64_t(r));
            return bench.experts_only({a > 0, a > 1, false}, a == 3);
        });
        print(json, "experts, slots by the CPU", experts[0]);
        print(json, "added, slots in a buffer", minus(experts[1], experts[0]));
        print(json, "added, and indirect grids", minus(experts[2], experts[0]));
        print(json, "added, and written by GPU", minus(experts[3], experts[0]));

        constexpr uint32_t widths[] = {0, 1, 3, 8};
        const auto router = rounds_of(std::size(widths), rounds, warmup, [&](size_t a, int) { return bench.router(widths[a]); });
        for (size_t a = 1; a < std::size(widths); ++a) print(json, "router, positions " + std::to_string(widths[a]), minus(router[a], router[0]));

        constexpr uint32_t sizes[] = {45, 90, 180};
        const auto encoding = rounds_of(2 * std::size(sizes), rounds, warmup, [&](size_t a, int) { return bench.encoding(sizes[a / 2], a % 2 == 0); });
        for (size_t a = 0; a < encoding.size(); ++a)
            print(json, std::string(a % 2 ? "unretained, " : "encode, ") + "dispatches " + std::to_string(sizes[a / 2]), encoding[a]);

        if (!json_path.empty()) {
            std::ofstream out(json_path);
            out << "{\n\"format\": \"chain-v1\",\n\"device\": \"" << bench.name() << "\",\n\"rounds\": " << rounds << ",\n\"batch_gpu_us\": " << bench.batch_us() << ",\n\"experts_gpu_us\": " << bench.experts_us()
                << ",\n\"dense_rows\": " << bench.dense_rows() << ",\n\"us\": {\n" << json.text.str() << "\n}\n}\n";
            out.close();
            check(static_cast<bool>(out), "could not write " + json_path);
        }
    }
    printf("PASS every chain gave the same outputs\n");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAILED %s\n", e.what());
    return 1;
}
