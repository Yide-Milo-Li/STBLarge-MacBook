#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

using StblMTLBuffer = id<MTLBuffer>;

#include "metal/compute/dispatcher.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

#include "core/f11_format.h"
#include "metal/compute/host_clock.h"
#include "metal/compute/keep_warm.h"
#include "metal/compute/validate.h"

namespace stbl::metal::compute {

namespace {

struct F11DecodeViewParams {
    uint64_t w_offset_bytes;
    uint64_t exc_offset_bytes;
    uint64_t out_offset_bytes;
    uint64_t exc_base_sub;
    uint32_t rows;
    uint32_t k;
    uint32_t decode_kind;
    uint32_t reserved1;
};
static_assert(sizeof(F11DecodeViewParams) == 48, "F11DecodeViewParams layout");

struct GemvBf16ViewParams {
    uint64_t w_offset_bytes;
    uint64_t x_offset_bytes;
    uint64_t y_bf16_offset_bytes;
    uint64_t y_f32_offset_bytes;
    uint32_t rows;
    uint32_t k;
    uint32_t output_flags;
    uint32_t reserved;
};
static_assert(sizeof(GemvBf16ViewParams) == 48, "GemvBf16ViewParams layout");

struct GemvF11ViewParams {
    uint64_t w_offset_bytes;
    uint64_t exc_offset_bytes;
    uint64_t x_offset_bytes;
    uint64_t y_bf16_offset_bytes;
    uint64_t y_f32_offset_bytes;
    uint64_t exc_base_sub;
    uint64_t path_offset_bytes;
    uint32_t rows;
    uint32_t k;
    uint32_t output_flags;
    uint32_t reserved;
};
static_assert(sizeof(GemvF11ViewParams) == 72, "GemvF11ViewParams layout");

struct SwiGluViewParams {
    uint64_t gu_offset_bytes;
    uint64_t mid_bf16_offset_bytes;
    uint64_t mid_f32_offset_bytes;
    uint64_t silu_f32_offset_bytes;
    uint64_t gu_stride_elems;
    uint64_t mid_stride_elems;
    uint32_t inter;
    uint32_t output_flags;
    uint32_t count;
    uint32_t reserved;
};
static_assert(sizeof(SwiGluViewParams) == 64, "SwiGluViewParams layout");

struct WeightedSumViewParams {
    uint64_t in_offset_bytes;
    uint64_t in_stride_elems;
    uint64_t sum_bf16_offset_bytes;
    uint64_t sum_f32_offset_bytes;
    uint64_t terms_offset_bytes;
    uint64_t terms_stride_elems;
    uint32_t dim;
    uint32_t count;
    uint32_t output_flags;
    uint32_t reserved;
    float weights[kMaxWeightedSumTerms];
};
static_assert(sizeof(WeightedSumViewParams) == 96, "WeightedSumViewParams layout");
static_assert(kMaxWeightedSumTerms == 8, "weighted_sum_bf16_view declares float weights[8]");

struct MoeCombineViewParams {
    uint64_t gate_offset_bytes;
    uint64_t shared_offset_bytes;
    uint64_t routed_offset_bytes;
    uint64_t out_offset_bytes;
    uint64_t gated_offset_bytes;
    uint64_t sig_f32_offset_bytes;
    uint32_t dim;
    uint32_t output_flags;
};
static_assert(sizeof(MoeCombineViewParams) == 56, "MoeCombineViewParams layout");

struct ControlGemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t batch_stride_elems;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct ControlF11GemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t expert_bytes;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct ControlF11DecParams {
    uint32_t rows;
    uint32_t k;
};

bool set_err(ComputeError &err, const char *field, const std::string &msg) {
    err.field = field ? field : "";
    err.message = msg;
    return false;
}

std::string sha256_bytes_hex(const std::string &bytes) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    const auto block = [&](const uint8_t *in) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t)in[4 * i] << 24 | (uint32_t)in[4 * i + 1] << 16 |
                   (uint32_t)in[4 * i + 2] << 8 | (uint32_t)in[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   w[i - 7] + (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };
    const uint8_t *data = reinterpret_cast<const uint8_t *>(bytes.data());
    const size_t n = bytes.size();
    const size_t full = (n / 64) * 64;
    for (size_t i = 0; i < full; i += 64) block(data + i);
    uint8_t tail[128] = {};
    if (n > full) memcpy(tail, data + full, n - full);
    tail[n - full] = 0x80;
    const size_t len = (n - full + 9 <= 64) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(n) * 8ull;
    for (int i = 0; i < 8; ++i) tail[len - 1 - i] = static_cast<uint8_t>(bit_len >> (8 * i));
    for (size_t i = 0; i < len; i += 64) block(tail + i);
    char hex[65];
    for (int i = 0; i < 8; ++i) snprintf(hex + 8 * i, 9, "%08x", h[i]);
    return std::string(hex, 64);
}

bool read_file_string(const std::string &path, std::string &out, const char *field, ComputeError &err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return set_err(err, field, "cannot open file: " + path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    if (!ifs && !ifs.eof()) {
        return set_err(err, field, "failed reading file: " + path);
    }
    out = ss.str();
    return true;
}

// The entries of kF11ColumnsLibrary: one SIMD group for 2 to 4 columns, two for 5 to 8.
constexpr const char *kF11ColumnsKernel = "gemv_f11_columns";
constexpr NSUInteger kF11ColumnsThreads = 32, kF11TilesThreads = 64;

std::string f11_columns_kernel(uint32_t count) {
    return count <= 4 ? kF11ColumnsKernel : "gemv_f11_tiles_c" + std::to_string(count);
}

bool make_checked_pso(id<MTLDevice> device,
                      id<MTLLibrary> lib,
                      NSString *fn_name,
                      NSUInteger min_tg_threads,
                      uint32_t expected_simd_width,
                      id<MTLComputePipelineState> __strong &out_pso,
                      uint32_t &observed_simd_width,
                      uint32_t &observed_max_tg_threads,
                      ComputeError &err) {
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        return set_err(err, "kernel_function", std::string("missing Metal kernel: ") + fn_name.UTF8String);
    }
    NSError *ns_err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&ns_err];
    if (!pso) {
        return set_err(err, "pipeline",
                       std::string("failed compiling pipeline ") + fn_name.UTF8String + ": " +
                           (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
    }
    if (pso.threadExecutionWidth != expected_simd_width) {
        return set_err(err, "simd_width",
                       std::string("unexpected threadExecutionWidth for ") + fn_name.UTF8String + ": got " +
                           std::to_string(pso.threadExecutionWidth) + ", expected " +
                           std::to_string(expected_simd_width));
    }
    if (pso.maxTotalThreadsPerThreadgroup < min_tg_threads) {
        return set_err(err, "threadgroup_limit",
                       std::string("maxTotalThreadsPerThreadgroup too small for ") + fn_name.UTF8String + ": " +
                           std::to_string(pso.maxTotalThreadsPerThreadgroup) + " < " +
                           std::to_string(min_tg_threads));
    }
    if (pso.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
        return set_err(err, "threadgroup_memory",
                       std::string("staticThreadgroupMemoryLength exceeds device limit for ") + fn_name.UTF8String);
    }
    observed_simd_width = static_cast<uint32_t>(pso.threadExecutionWidth);
    observed_max_tg_threads = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
    out_pso = pso;
    return true;
}

bool control_exc_need(uint64_t exc_bytes, uint64_t &out, ComputeError &err) {
    uint64_t slack_end = 0;
    uint64_t aligned_end = 0;
    if (!checked_add_u64(exc_bytes, f11::kSlack, slack_end) ||
        !checked_add_u64(exc_bytes & ~3ull, 8ull, aligned_end)) {
        return set_err(err, "buffers", "control exception byte size overflows uint64");
    }
    out = std::max(slack_end, aligned_end);
    return true;
}

bool wait_and_check_cmd(id<MTLCommandBuffer> cmd, const char *stage, ComputeError &err) {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
        return set_err(err, stage,
                       cmd.error ? cmd.error.localizedDescription.UTF8String : "Metal command buffer failed");
    }
    return true;
}

bool option_on(const char *name) {
    const char *value = std::getenv(name);
    return value && !strcmp(value, "1");
}

// Where the time between submissions goes (STBL_METAL_WAIT_STATS=1), summed over wait() calls.
struct WaitStats {
    uint64_t submissions = 0;
    double gpu = 0.0, commit_to_start = 0.0, end_to_cpu = 0.0;

    void print() const {
        const double n = submissions ? static_cast<double>(submissions) : 1.0;
        fprintf(stderr, "[metal-wait] submissions %llu gpu_ms %.1f mean_us: gpu %.1f commit_to_start %.1f end_to_cpu %.1f\n",
                static_cast<unsigned long long>(submissions), gpu * 1e3, gpu / n * 1e6, commit_to_start / n * 1e6,
                end_to_cpu / n * 1e6);
    }
};

struct DispatcherState {
    std::mutex mu;
    InFlightLedger ledger;
    uint64_t next_submission = 1;
    WaitStats waits;
    double last_gpu_end = 0.0;  // GPUEndTime of the last batch that a wait() saw complete
};

struct InFlightLease {
    std::shared_ptr<DispatcherState> state;
    uint64_t submission = 0;

    InFlightLease() = default;
    ~InFlightLease() { release(); }

    InFlightLease(const InFlightLease &) = delete;
    InFlightLease &operator=(const InFlightLease &) = delete;

    void release() {
        if (state) {
            {
                std::lock_guard<std::mutex> lock(state->mu);
                state->ledger.release(submission);
            }
            state.reset();
        }
    }
};

struct EncodedF11Binding {
    std::weak_ptr<F11KBindingTable> bindings;
    uint64_t offset_bytes = 0;
    F11KBindingToken token = kInvalidF11KBindingToken;
};

bool verify_f11_bindings_locked(const std::vector<EncodedF11Binding> &refs, ComputeError &err) {
    for (const EncodedF11Binding &ref : refs) {
        auto tbl = ref.bindings.lock();
        if (!tbl) {
            return set_err(err, "f11_binding",
                           "weight DeviceBuffer for F11 K block at offset " + std::to_string(ref.offset_bytes) +
                               " was destroyed before commit");
        }
        if (!tbl->has_token(ref.offset_bytes, ref.token, err)) {
            return false;
        }
    }
    return true;
}

void append_gemv_uses(const ProjectionView &view, const PathStatsTarget *stats, std::vector<SliceUse> &uses) {
    uses.push_back({view.weights, false});
    uses.push_back({view.input, false});
    if (view.layout == WeightLayout::kF11K) uses.push_back({view.exceptions, false});
    if ((view.output_flags & kOutputBf16) != 0) uses.push_back({view.output_bf16, true});
    if ((view.output_flags & kOutputF32) != 0) uses.push_back({view.output_f32, true});
    if (stats) uses.push_back({stats->slice, true});
}

// Exact duplicates are optional to fold. Keep the search local when a batch
// spans many layers. Older uses stay in the ledger, including every write.
void append_recent_uses(std::vector<SliceUse> &dst, const SliceUse *src, size_t n) {
    constexpr size_t recent = 48;
    for (size_t i = 0; i < n; ++i) {
        const SliceUse &u = src[i];
        bool merged = false;
        for (size_t j = dst.size() > recent ? dst.size() - recent : 0; j < dst.size(); ++j) {
            SliceUse &x = dst[j];
            if (x.slice.buffer_id == u.slice.buffer_id &&
                x.slice.offset_bytes == u.slice.offset_bytes &&
                x.slice.length_bytes == u.slice.length_bytes) {
                x.write = x.write || u.write;
                merged = true;
                break;
            }
        }
        if (!merged) dst.push_back(u);
    }
}

bool disjoint_writes(const SliceUse *uses, size_t count, ComputeError &err) {
    for (size_t i = 0; i < count; ++i) {
        if (!uses[i].write) continue;
        for (size_t j = 0; j < count; ++j) {
            if (i != j && slices_overlap(uses[i].slice, uses[j].slice))
                return set_err(err, "overlap", "dispatch output overlaps another argument");
        }
    }
    return true;
}

struct EncoderState {
    id<MTLComputePipelineState> pso = nil;
    id<MTLBuffer> buf[31] = {};
    uint64_t off[31] = {};
    std::vector<SliceUse> wave_uses;

    void prepare_wave(id<MTLComputeCommandEncoder> enc, const SliceUse *new_uses, size_t n_new) {
        bool hazard = false;
        for (size_t i = 0; i < n_new && !hazard; ++i) {
            const SliceUse &u = new_uses[i];
            for (const SliceUse &prev : wave_uses) {
                if ((u.write || prev.write) && slices_overlap(u.slice, prev.slice)) {
                    hazard = true;
                    break;
                }
            }
        }
        if (hazard) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            wave_uses.clear();
        }
        wave_uses.insert(wave_uses.end(), new_uses, new_uses + n_new);
    }

    void set_pso(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> next) {
        if (pso != next) {
            pso = next;
            [enc setComputePipelineState:next];
        }
    }

    void set_buf(id<MTLComputeCommandEncoder> enc, NSUInteger idx, id<MTLBuffer> b, NSUInteger offset = 0) {
        if (buf[idx] != b || off[idx] != offset) {
            buf[idx] = b;
            off[idx] = offset;
            [enc setBuffer:b offset:offset atIndex:idx];
        }
    }

    void set_bytes(id<MTLComputeCommandEncoder> enc, NSUInteger idx, const void *ptr, NSUInteger len) {
        // setBytes overwrites the resource table slot in Metal, invalidating any cached setBuffer.
        buf[idx] = nil;
        off[idx] = 0;
        [enc setBytes:ptr length:len atIndex:idx];
    }
};

}  // namespace

struct F11VariantPipeline {
    F11GemvVariant variant;
    id<MTLComputePipelineState> pso = nil;
};

struct DeviceBuffer::Impl {
    StblMTLBuffer mtl_buf = nil;
    uint64_t length = 0;
    std::weak_ptr<DispatcherState> owner_state;
    std::shared_ptr<F11KBindingTable> f11_k_bindings = std::make_shared<F11KBindingTable>();
};

DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer &&other) noexcept = default;
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&other) noexcept = default;

bool DeviceBuffer::valid() const {
    return impl_ && impl_->mtl_buf != nil && impl_->mtl_buf.contents != nullptr;
}

BufferId DeviceBuffer::id() const {
    if (!valid()) return kInvalidBufferId;
    return static_cast<BufferId>(reinterpret_cast<uintptr_t>((__bridge const void *)impl_->mtl_buf));
}

uint64_t DeviceBuffer::bytes() const {
    return valid() ? impl_->length : 0;
}

void *DeviceBuffer::contents() const {
    return valid() ? impl_->mtl_buf.contents : nullptr;
}

BufferSlice DeviceBuffer::slice(uint64_t offset_bytes, uint64_t length_bytes) const {
    return BufferSlice{id(), bytes(), offset_bytes, length_bytes};
}

struct CommandBatch::Impl {
    enum class State { kEncoding, kFailed, kInFlight, kDone };

    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;  // nil once encoding has ended
    std::shared_ptr<DispatcherState> dispatcher_state;
    uint64_t submission = 0;
    std::vector<SliceUse> uses;
    EncoderState enc_state;

    std::vector<EncodedF11Binding> f11_bindings;
    uint32_t dispatches = 0;
    State state = State::kEncoding;
    bool early = false;              // commit_early()
    id<MTLCommandBuffer> after = nil;  // commit_after(): the batch that the device finishes first
    std::chrono::steady_clock::time_point committed_at;
    double commit_seconds = 0.0;  // the same moment on the clock of the GPU times

    void fail_encoding() {
        if (enc != nil) {
            [enc endEncoding];
            enc = nil;
        }
        state = State::kFailed;
    }

    ~Impl() {
        // Metal requires endEncoding before an encoder is released.
        if (enc != nil) {
            [enc endEncoding];
        }
        // A submission still running reads and writes its buffers; hold on until it is done.
        if (state == State::kInFlight) {
            [cmd waitUntilCompleted];
            if (dispatcher_state) {
                std::lock_guard<std::mutex> lock(dispatcher_state->mu);
                dispatcher_state->ledger.release(submission);
            }
        }
    }
};

CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
CommandBatch::CommandBatch(CommandBatch &&other) noexcept = default;
CommandBatch &CommandBatch::operator=(CommandBatch &&other) noexcept = default;

uint32_t CommandBatch::dispatches() const {
    return impl_ ? impl_->dispatches : 0u;
}

bool CommandBatch::in_flight() const {
    return impl_ && impl_->state == Impl::State::kInFlight;
}

struct Dispatcher::Impl {
    struct Auxiliary {
        std::string hash;
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
    };
    MTLCompileOptions *options = nil;
    std::mutex library_mu;
    std::map<std::string, Auxiliary> libraries;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLLibrary> control_library = nil;
    id<MTLBuffer> dummy_buf = nil;

    id<MTLComputePipelineState> pso_f11_decode = nil;
    id<MTLComputePipelineState> pso_f11_decode_dec4 = nil;
    id<MTLComputePipelineState> pso_gemv_bf16 = nil;
    std::vector<F11VariantPipeline> f11_variants;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_weighted_sum = nil;
    id<MTLComputePipelineState> pso_combine = nil;

    std::shared_ptr<DispatcherState> state = std::make_shared<DispatcherState>();
    const bool wait_stats = option_on("STBL_METAL_WAIT_STATS");
    std::unique_ptr<KeepWarm> warm;  // after start_keep_warm()

    ~Impl() {
        if (warm) warm->stop();
        if (!wait_stats) return;
        state->waits.print();
        if (!warm) return;
        const KeepWarm::Stats s = warm->stats();
        fprintf(stderr, "[metal-warm] spans %llu fillers %llu gpu_ms %.1f cpu_ms %.1f failed %d\n",
                static_cast<unsigned long long>(s.spans), static_cast<unsigned long long>(s.fillers), s.gpu * 1e3, s.cpu * 1e3, s.failed);
    }

    id<MTLComputePipelineState> pso_control_f11_decode = nil;
    id<MTLComputePipelineState> pso_control_gemv_bf16 = nil;
    id<MTLComputePipelineState> pso_control_gemv_f11 = nil;

    DeviceCapabilities caps;
    CompilerSettings settings;

    bool admit_sync(const std::vector<SliceUse> &uses,
                    InFlightLease &lease,
                    ComputeError &err,
                    const std::vector<EncodedF11Binding> *f11_bindings = nullptr) const {
        std::lock_guard<std::mutex> lock(state->mu);
        if (f11_bindings && !verify_f11_bindings_locked(*f11_bindings, err)) {
            return false;
        }
        if (state->next_submission == UINT64_MAX) {
            return set_err(err, "in_flight", "submission counter exhausted");
        }
        const uint64_t sub = state->next_submission;
        if (!state->ledger.admit(sub, uses, err)) {
            return false;
        }
        ++state->next_submission;
        lease.state = state;
        lease.submission = sub;
        return true;
    }

    bool check_buf_owner(const DeviceBuffer &buf, const char *field, ComputeError &err) const {
        if (!buf.valid() || buf.impl_->owner_state.lock() != state) {
            return set_err(err, field, "DeviceBuffer belongs to another Dispatcher");
        }
        return true;
    }

    bool check_buf_matches(const DeviceBuffer *buf,
                           const BufferSlice &slice,
                           const char *field,
                           ComputeError &err) const {
        if (!buf || !buf->valid()) {
            return set_err(err, field, "null or invalid DeviceBuffer");
        }
        if (!check_buf_owner(*buf, field, err)) {
            return false;
        }
        if (buf->id() != slice.buffer_id || buf->bytes() != slice.buffer_bytes) {
            return set_err(err, field, "DeviceBuffer identity or size does not match view BufferSlice");
        }
        return true;
    }

    id<MTLComputePipelineState> f11_pso(const F11GemvVariant &v) const {
        for (const auto &e : f11_variants) {
            if (e.variant.decode == v.decode && e.variant.stage_words == v.stage_words) return e.pso;
        }
        return nil;
    }

    // Everything that can refuse a GEMV dispatch, in one place for run_gemv, run_gemv_f11 and
    // time_gemv_batch. f11_variant is ignored for a BF16 view.
    bool check_gemv(const ProjectionView &view,
                    const ProjectionBuffers &bufs,
                    const F11GemvVariant &f11_variant,
                    const PathStatsTarget *stats,
                    ComputeError &err,
                    F11KBindingToken *out_f11_token = nullptr) const;

    // Adds one GEMV dispatch to an open encoder. The view must have passed check_gemv.
    void encode_gemv(id<MTLComputeCommandEncoder> enc,
                     EncoderState *enc_state,
                     const ProjectionView &view,
                     const ProjectionBuffers &bufs,
                     const F11GemvVariant &f11_variant,
                     const PathStatsTarget *stats) const;

    bool check_swiglu(const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const;
    void encode_swiglu(id<MTLComputeCommandEncoder> enc,
                       EncoderState *enc_state,
                       const SwiGluView &view,
                       const SwiGluBuffers &bufs) const;

    bool check_weighted_sum(const WeightedSumView &view, const WeightedSumBuffers &bufs, ComputeError &err) const;
    void encode_weighted_sum(id<MTLComputeCommandEncoder> enc,
                             EncoderState *enc_state,
                             const WeightedSumView &view,
                             const WeightedSumBuffers &bufs) const;

    bool check_combine(const CombineView &view, const CombineBuffers &bufs, ComputeError &err) const;
    void encode_combine(id<MTLComputeCommandEncoder> enc,
                        EncoderState *enc_state,
                        const CombineView &view,
                        const CombineBuffers &bufs) const;

    // The batch's state when it can take another dispatch; otherwise nullptr with err set.
    CommandBatch::Impl *open_batch(CommandBatch &batch, ComputeError &err) const;

    // `after`: a batch in flight that this one may conflict with, or null.
    bool commit(CommandBatch &batch, const CommandBatch::Impl *after, bool early, ComputeError &err) const;

    bool run_decode(const DecodeView &view,
                    const DecodeBuffers &bufs,
                    id<MTLComputePipelineState> pso,
                    uint32_t decode_kind,
                    const char *stage,
                    ComputeError &err) const;
};

Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;

bool Dispatcher::create(const std::string &kernels_path,
                        const std::string &control_kernels_path,
                        std::unique_ptr<Dispatcher> &out,
                        ComputeError &err) {
    out.reset();
    err = ComputeError{};
    @autoreleasepool {
        std::string kernel_src;
        if (!read_file_string(kernels_path, kernel_src, "kernels_path", err)) {
            return false;
        }
        std::string control_src;
        if (!control_kernels_path.empty()) {
            if (!read_file_string(control_kernels_path, control_src, "control_kernels_path", err)) {
                return false;
            }
            // A named but empty file would otherwise read as "no controls requested".
            if (control_src.empty()) {
                return set_err(err, "control_kernels_path", "control kernel source is empty: " + control_kernels_path);
            }
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return set_err(err, "metal_device", "MTLCreateSystemDefaultDevice() returned nil");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            return set_err(err, "command_queue", "failed creating Metal command queue");
        }

        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_2;

        auto impl = std::make_unique<Impl>();
        impl->device = device;
        impl->queue = queue;
        impl->settings.language_version = "MTLLanguageVersion3_2";

        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            impl->settings.math_mode = "MTLMathModeSafe";
            impl->settings.math_floating_point_functions = "MTLMathFloatingPointFunctionsPrecise";
            impl->settings.fast_math_enabled = false;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            impl->settings.math_mode = "legacy_fastMathEnabled_NO";
            impl->settings.math_floating_point_functions = "legacy_default";
            impl->settings.fast_math_enabled = (opts.fastMathEnabled == YES);
#pragma clang diagnostic pop
        }

        impl->options = opts;
        impl->settings.kernel_sha256 = sha256_bytes_hex(kernel_src);
        if (!control_src.empty()) {
            impl->settings.control_kernel_sha256 = sha256_bytes_hex(control_src);
        }

        NSError *ns_err = nil;
        NSString *ns_src = [[NSString alloc] initWithBytes:kernel_src.data()
                                                    length:kernel_src.size()
                                                  encoding:NSUTF8StringEncoding];
        if (!ns_src) {
            return set_err(err, "kernels_path", "kernel source is not valid UTF-8");
        }
        impl->library = [device newLibraryWithSource:ns_src options:opts error:&ns_err];
        if (!impl->library) {
            return set_err(err, "compile",
                           std::string("MSL 3.2 compilation failed: ") +
                               (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
        }

        uint32_t simd_w = 0;
        uint32_t max_tg = UINT32_MAX;
        auto check_pso = [&](NSString *name, NSUInteger min_tg, id<MTLComputePipelineState> __strong &dst) -> bool {
            uint32_t w = 0, m = 0;
            if (!make_checked_pso(device, impl->library, name, min_tg, 32u, dst, w, m, err)) {
                return false;
            }
            simd_w = w;
            if (m < max_tg) max_tg = m;
            return true;
        };

        if (!check_pso(@"f11_decode_k_view", 128, impl->pso_f11_decode) ||
            !check_pso(@"f11_decode_k_dec4_view", 128, impl->pso_f11_decode_dec4) ||
            !check_pso(@"gemv_bf16_k_view", 128, impl->pso_gemv_bf16) ||
            !check_pso(@"swiglu_bf16_view", 256, impl->pso_swiglu) ||
            !check_pso(@"weighted_sum_bf16_view", 256, impl->pso_weighted_sum) ||
            !check_pso(@"moe_combine_bf16_view", 256, impl->pso_combine)) {
            return false;
        }
        for (F11DecodeKind decode : kF11DecodeKinds) {
            for (uint32_t stage_words : kF11StageWordChoices) {
                F11VariantPipeline entry;
                entry.variant = F11GemvVariant{decode, stage_words};
                const std::string fn = "gemv_f11_k_" + f11_gemv_variant_name(entry.variant) + "_view";
                if (!check_pso([NSString stringWithUTF8String:fn.c_str()], 128, entry.pso)) {
                    return false;
                }
                impl->f11_variants.push_back(entry);
            }
        }

        if (!control_src.empty()) {
            NSString *ns_p0 = [[NSString alloc] initWithBytes:control_src.data()
                                                       length:control_src.size()
                                                     encoding:NSUTF8StringEncoding];
            if (!ns_p0) {
                return set_err(err, "control_kernels_path", "control kernel source is not valid UTF-8");
            }
            impl->control_library = [device newLibraryWithSource:ns_p0 options:opts error:&ns_err];
            if (!impl->control_library) {
                return set_err(err, "control_compile",
                               std::string("control MSL 3.2 compilation failed: ") +
                                   (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
            }
            auto check_p0 = [&](NSString *name, id<MTLComputePipelineState> __strong &dst) -> bool {
                uint32_t w = 0, m = 0;
                if (!make_checked_pso(device, impl->control_library, name, 128, 32u, dst, w, m, err)) {
                    return false;
                }
                if (m < max_tg) max_tg = m;
                return true;
            };
            if (!check_p0(@"f11_decode_k", impl->pso_control_f11_decode) ||
                !check_p0(@"gemv_bf16_k", impl->pso_control_gemv_bf16) ||
                !check_p0(@"gemv_f11_k", impl->pso_control_gemv_f11)) {
                return false;
            }
        }

        impl->dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!impl->dummy_buf || !impl->dummy_buf.contents) {
            return set_err(err, "dummy_buffer", "failed allocating internal Metal dummy buffer");
        }
        memset(impl->dummy_buf.contents, 0, 64);

        impl->caps.name = device.name ? device.name.UTF8String : "unknown";
        impl->caps.thread_execution_width = simd_w;
        impl->caps.max_total_threads_per_threadgroup = max_tg;
        impl->caps.max_threadgroup_memory_bytes = static_cast<uint64_t>(device.maxThreadgroupMemoryLength);
        impl->caps.max_buffer_length_bytes = static_cast<uint64_t>(device.maxBufferLength);
        impl->caps.has_unified_memory = (device.hasUnifiedMemory == YES);

        out = std::unique_ptr<Dispatcher>(new Dispatcher(std::move(impl)));
        return true;
    }
}

const DeviceCapabilities &Dispatcher::device_caps() const {
    return impl_->caps;
}

const CompilerSettings &Dispatcher::compiler_settings() const {
    return impl_->settings;
}

bool Dispatcher::has_control_kernels() const {
    return impl_->control_library != nil;
}

bool Dispatcher::alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &err) const {
    err = ComputeError{};
    out = DeviceBuffer{};
    if (bytes == 0) {
        return set_err(err, "alloc_bytes", "cannot allocate zero-byte Metal buffer");
    }
    if (bytes > impl_->caps.max_buffer_length_bytes) {
        return set_err(err, "alloc_bytes",
                       "requested " + std::to_string(bytes) + " bytes exceeds maxBufferLength " +
                           std::to_string(impl_->caps.max_buffer_length_bytes));
    }
    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                       options:MTLResourceStorageModeShared];
        if (!buf || !buf.contents) {
            return set_err(err, "alloc_shared", "newBufferWithLength failed");
        }
        auto b_impl = std::make_unique<DeviceBuffer::Impl>();
        b_impl->mtl_buf = buf;
        b_impl->length = bytes;
        b_impl->owner_state = impl_->state;
        out.impl_ = std::move(b_impl);
        return true;
    }
}

bool Dispatcher::bind_f11_k_block(DeviceBuffer &weights, const F11KBinding &binding, ComputeError &err) const {
    return bind_f11_k_block(weights, binding, F11KBlockCheck::kFullScan, err);
}

bool Dispatcher::bind_f11_k_block(DeviceBuffer &weights,
                                  const F11KBinding &binding,
                                  F11KBlockCheck check,
                                  ComputeError &err) const {
    err = ComputeError{};
    if (check != F11KBlockCheck::kFullScan && check != F11KBlockCheck::kRecords) {
        return set_err(err, "check", "unknown F11 K block check " + std::to_string(static_cast<int>(check)));
    }
    if (!weights.valid()) {
        return set_err(err, "weights", "null or invalid DeviceBuffer");
    }
    if (!impl_->check_buf_owner(weights, "weights", err)) {
        return false;
    }
    const uint64_t span = f11_k_binding_span_bytes(binding);
    const BufferSlice range{weights.id(), weights.bytes(), binding.offset_bytes, span};
    const uint8_t *bytes_ptr = static_cast<const uint8_t *>(weights.contents());
    const uint64_t buf_bytes = weights.bytes();
    auto bindings = weights.impl_->f11_k_bindings;

    // Protect the block range in the ledger and drop any overlapping binding under mu, then run
    // the block's check (the O(rows * k) record/code scan, or the records alone) outside the
    // mutex so unrelated requests are not blocked.
    InFlightLease lease;
    {
        std::lock_guard<std::mutex> lock(impl_->state->mu);
        if (impl_->state->next_submission == UINT64_MAX) {
            return set_err(err, "in_flight", "submission counter exhausted");
        }
        const uint64_t sub = impl_->state->next_submission;
        if (!impl_->state->ledger.admit(sub, {SliceUse{range, true}}, err)) {
            return false;
        }
        ++impl_->state->next_submission;
        lease.state = impl_->state;
        lease.submission = sub;
        bindings->erase_overlapping(binding);
    }

    const bool valid = check == F11KBlockCheck::kRecords
                           ? validate_f11_k_block_records(bytes_ptr, buf_bytes, binding, err)
                           : validate_f11_k_block(bytes_ptr, buf_bytes, binding, err);
    if (!valid) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(impl_->state->mu);
        const bool ok = bindings->insert_validated(binding, check, err);
        impl_->state->ledger.release(lease.submission);
        lease.state.reset();
        return ok;
    }
}

bool Dispatcher::Impl::run_decode(const DecodeView &view,
                                  const DecodeBuffers &bufs,
                                  id<MTLComputePipelineState> pso,
                                  uint32_t decode_kind,
                                  const char *stage,
                                  ComputeError &err) const {
    if (!validate_decode_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.weights, view.weights, "weights", err) ||
        !check_buf_matches(bufs.exceptions, view.exceptions, "exceptions", err) ||
        !check_buf_matches(bufs.output_bf16, view.output_bf16, "output_bf16", err)) {
        return false;
    }
    InFlightLease lease;
    {
        std::lock_guard<std::mutex> lock(state->mu);
        F11KBlockCheck block_check = F11KBlockCheck::kFullScan;
        if (!bufs.weights->impl_->f11_k_bindings->match(view.weights, view.rows, view.k,
                                                        view.exception_base, view.exception_length, err,
                                                        nullptr, &block_check) ||
            !validate_f11_k_exception_guard(block_check, view.exception_mode, view.exceptions,
                                            view.exception_base, view.exception_length, view.k, err)) {
            return false;
        }
        if (state->next_submission == UINT64_MAX) {
            return set_err(err, "in_flight", "submission counter exhausted");
        }
        const uint64_t sub = state->next_submission;
        if (!state->ledger.admit(sub, {{view.weights, false}, {view.exceptions, false}, {view.output_bf16, true}},
                                 err)) {
            return false;
        }
        ++state->next_submission;
        lease.state = state;
        lease.submission = sub;
    }

    @autoreleasepool {
        F11DecodeViewParams params{
            view.weights.offset_bytes,
            view.exceptions.offset_bytes,
            view.output_bf16.offset_bytes,
            exception_base_sub(view.exception_mode, view.exception_base),
            static_cast<uint32_t>(view.rows),
            static_cast<uint32_t>(view.k),
            decode_kind,
            0u,
        };
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");

        [enc setComputePipelineState:pso];
        [enc setBuffer:bufs.weights->impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:bufs.exceptions->impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:bufs.output_bf16->impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(view.rows) * 8ull + 127ull) / 128ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, stage, err);
    }
}

bool Dispatcher::run_f11_decode(const DecodeView &view, const DecodeBuffers &bufs, ComputeError &err) const {
    return impl_->run_decode(view, bufs, impl_->pso_f11_decode, 0u, "f11_decode_k_view", err);
}

bool Dispatcher::run_f11_decode_dec4(const DecodeView &view,
                                     const DecodeBuffers &bufs,
                                     F11DecodeKind kind,
                                     ComputeError &err) const {
    if (kind != F11DecodeKind::kDec4Bytes && kind != F11DecodeKind::kDec4Words) {
        return set_err(err, "decode_kind", "run_f11_decode_dec4 takes kDec4Bytes or kDec4Words");
    }
    return impl_->run_decode(view, bufs, impl_->pso_f11_decode_dec4, static_cast<uint32_t>(kind),
                             "f11_decode_k_dec4_view", err);
}

bool Dispatcher::Impl::check_gemv(const ProjectionView &view,
                                  const ProjectionBuffers &bufs,
                                  const F11GemvVariant &f11_variant,
                                  const PathStatsTarget *stats,
                                  ComputeError &err,
                                  F11KBindingToken *out_f11_token) const {
    if (out_f11_token) *out_f11_token = kInvalidF11KBindingToken;
    if (!validate_projection_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.weights, view.weights, "weights", err) ||
        !check_buf_matches(bufs.input, view.input, "input", err)) {
        return false;
    }
    if (view.layout == WeightLayout::kF11K) {
        if (!check_buf_matches(bufs.exceptions, view.exceptions, "exceptions", err)) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(state->mu);
            F11KBlockCheck block_check = F11KBlockCheck::kFullScan;
            if (!bufs.weights->impl_->f11_k_bindings->match(view.weights, view.rows, view.k,
                                                            view.exception_base, view.exception_length, err,
                                                            out_f11_token, &block_check) ||
                !validate_f11_k_exception_guard(block_check, view.exception_mode, view.exceptions,
                                                view.exception_base, view.exception_length, view.k, err)) {
                if (out_f11_token) *out_f11_token = kInvalidF11KBindingToken;
                return false;
            }
        }
        if (f11_pso(f11_variant) == nil) {
            return set_err(err, "f11_variant",
                           "unsupported F11 GEMV variant: " + f11_gemv_variant_name(f11_variant));
        }
    }
    if ((view.output_flags & kOutputBf16) != 0 &&
        !check_buf_matches(bufs.output_bf16, view.output_bf16, "output_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputF32) != 0 &&
        !check_buf_matches(bufs.output_f32, view.output_f32, "output_f32", err)) {
        return false;
    }
    if (stats) {
        if (!validate_path_stats_slice(view, stats->slice, err) ||
            !check_buf_matches(stats->buffer, stats->slice, "path_stats", err)) {
            return false;
        }
    }
    return true;
}

void Dispatcher::Impl::encode_gemv(id<MTLComputeCommandEncoder> enc,
                                   EncoderState *enc_state,
                                   const ProjectionView &view,
                                   const ProjectionBuffers &bufs,
                                   const F11GemvVariant &f11_variant,
                                   const PathStatsTarget *stats) const {
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    id<MTLBuffer> y16_buf = has_bf16 ? bufs.output_bf16->impl_->mtl_buf : dummy_buf;
    id<MTLBuffer> y32_buf = has_f32 ? bufs.output_f32->impl_->mtl_buf : dummy_buf;
    const uint64_t y16_off = has_bf16 ? view.output_bf16.offset_bytes : 0ull;
    const uint64_t y32_off = has_f32 ? view.output_f32.offset_bytes : 0ull;
    const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(view.rows) + 15ull) / 16ull);

    auto set_pso = [&](id<MTLComputePipelineState> p) {
        if (enc_state) enc_state->set_pso(enc, p);
        else [enc setComputePipelineState:p];
    };
    auto set_buf = [&](NSUInteger idx, id<MTLBuffer> b) {
        if (enc_state) enc_state->set_buf(enc, idx, b);
        else [enc setBuffer:b offset:0 atIndex:idx];
    };

    auto set_bytes = [&](NSUInteger idx, const void *ptr, NSUInteger len) {
        if (enc_state) enc_state->set_bytes(enc, idx, ptr, len);
        else [enc setBytes:ptr length:len atIndex:idx];
    };

    if (view.layout == WeightLayout::kBf16RowMajor) {
        GemvBf16ViewParams params{
            view.weights.offset_bytes,
            view.input.offset_bytes,
            y16_off,
            y32_off,
            static_cast<uint32_t>(view.rows),
            static_cast<uint32_t>(view.k),
            view.output_flags,
            0u,
        };
        set_pso(pso_gemv_bf16);
        set_buf(0, bufs.weights->impl_->mtl_buf);
        set_buf(1, bufs.input->impl_->mtl_buf);
        set_buf(2, y16_buf);
        set_buf(3, y32_buf);
        set_bytes(4, &params, sizeof(params));
    } else {
        GemvF11ViewParams params{
            view.weights.offset_bytes,
            view.exceptions.offset_bytes,
            view.input.offset_bytes,
            y16_off,
            y32_off,
            exception_base_sub(view.exception_mode, view.exception_base),
            stats ? stats->slice.offset_bytes : 0ull,
            static_cast<uint32_t>(view.rows),
            static_cast<uint32_t>(view.k),
            view.output_flags | (stats ? static_cast<uint32_t>(kOutputPathStats) : 0u),
            0u,
        };
        set_pso(f11_pso(f11_variant));
        set_buf(0, bufs.weights->impl_->mtl_buf);
        set_buf(1, bufs.exceptions->impl_->mtl_buf);
        set_buf(2, bufs.input->impl_->mtl_buf);
        set_buf(3, y16_buf);
        set_buf(4, y32_buf);
        set_buf(5, stats ? stats->buffer->impl_->mtl_buf : dummy_buf);
        set_bytes(6, &params, sizeof(params));
    }
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool Dispatcher::run_gemv(const ProjectionView &view, const ProjectionBuffers &bufs, ComputeError &err) const {
    return run_gemv_f11_or_bf16(view, bufs, kF11ControlVariant, nullptr, err);
}

bool Dispatcher::run_gemv_f11(const ProjectionView &view,
                              const ProjectionBuffers &bufs,
                              const F11GemvVariant &variant,
                              const PathStatsTarget *stats,
                              ComputeError &err) const {
    if (view.layout != WeightLayout::kF11K) {
        return set_err(err, "layout", "run_gemv_f11 takes an F11 K view");
    }
    return run_gemv_f11_or_bf16(view, bufs, variant, stats, err);
}

bool Dispatcher::run_gemv_f11_or_bf16(const ProjectionView &view,
                                      const ProjectionBuffers &bufs,
                                      const F11GemvVariant &f11_variant,
                                      const PathStatsTarget *stats,
                                      ComputeError &err) const {
    F11KBindingToken f11_token = kInvalidF11KBindingToken;
    if (!impl_->check_gemv(view, bufs, f11_variant, stats, err, &f11_token)) {
        return false;
    }
    std::vector<SliceUse> uses;
    append_gemv_uses(view, stats, uses);
    std::vector<EncodedF11Binding> f11_bindings;
    if (view.layout == WeightLayout::kF11K) {
        f11_bindings.push_back(
            EncodedF11Binding{bufs.weights->impl_->f11_k_bindings, view.weights.offset_bytes, f11_token});
    }
    InFlightLease lease;
    if (!impl_->admit_sync(uses, lease, err, view.layout == WeightLayout::kF11K ? &f11_bindings : nullptr)) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");
        impl_->encode_gemv(enc, nullptr, view, bufs, f11_variant, stats);
        [enc endEncoding];
        return wait_and_check_cmd(cmd, view.layout == WeightLayout::kBf16RowMajor ? "gemv_bf16_k_view" : "gemv_f11_k_view",
                                  err);
    }
}

bool Dispatcher::time_gemv_batch(const ProjectionView *views,
                                 const ProjectionBuffers *bufs,
                                 size_t count,
                                 const F11GemvVariant &f11_variant,
                                 GemvTiming &timing,
                                 ComputeError &err) const {
    const auto begin = std::chrono::steady_clock::now();
    timing = GemvTiming{};
    err = ComputeError{};
    if (!bufs) {
        return set_err(err, "batch", "projection batch needs buffers");
    }
    if (!validate_projection_batch(views, count, err)) {
        return false;
    }
    std::vector<EncodedF11Binding> f11_bindings;
    for (size_t i = 0; i < count; ++i) {
        F11KBindingToken f11_token = kInvalidF11KBindingToken;
        if (!impl_->check_gemv(views[i], bufs[i], f11_variant, nullptr, err, &f11_token)) {
            return false;
        }
        if (views[i].layout == WeightLayout::kF11K) {
            f11_bindings.push_back(
                EncodedF11Binding{bufs[i].weights->impl_->f11_k_bindings, views[i].weights.offset_bytes, f11_token});
        }
    }
    std::vector<SliceUse> uses;
    uses.reserve(count * 5u);
    for (size_t i = 0; i < count; ++i) {
        append_gemv_uses(views[i], nullptr, uses);
    }
    InFlightLease lease;
    if (!impl_->admit_sync(uses, lease, err, f11_bindings.empty() ? nullptr : &f11_bindings)) {
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");
        EncoderState enc_state;
        enc_state.wave_uses.reserve(uses.size());
        for (size_t i = 0; i < count; ++i) {
            SliceUse du[6];
            size_t dn = 0;
            du[dn++] = {views[i].weights, false};
            du[dn++] = {views[i].input, false};
            if (views[i].layout == WeightLayout::kF11K) du[dn++] = {views[i].exceptions, false};
            if ((views[i].output_flags & kOutputBf16) != 0) du[dn++] = {views[i].output_bf16, true};
            if ((views[i].output_flags & kOutputF32) != 0) du[dn++] = {views[i].output_f32, true};
            enc_state.prepare_wave(enc, du, dn);
            impl_->encode_gemv(enc, &enc_state, views[i], bufs[i], f11_variant, nullptr);
        }
        [enc endEncoding];
        const auto t0 = std::chrono::steady_clock::now();
        if (!wait_and_check_cmd(cmd, "gemv_batch", err)) {
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        timing.dispatches = static_cast<uint32_t>(count);
        timing.encode_seconds = std::chrono::duration<double>(t0 - begin).count();
        timing.wall_seconds = std::chrono::duration<double>(t1 - t0).count();
        timing.gpu_seconds = cmd.GPUEndTime - cmd.GPUStartTime;
        return true;
    }
}

bool Dispatcher::Impl::check_swiglu(const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const {
    if (!validate_swiglu_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.gate_up_bf16, view.gate_up_bf16, "gate_up_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputBf16) != 0 && !check_buf_matches(bufs.mid_bf16, view.mid_bf16, "mid_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputF32) != 0 && !check_buf_matches(bufs.mid_f32, view.mid_f32, "mid_f32", err)) {
        return false;
    }
    if ((view.output_flags & kOutputAuxF32) != 0 &&
        !check_buf_matches(bufs.silu_f32, view.silu_f32, "silu_f32", err)) {
        return false;
    }
    return true;
}

void Dispatcher::Impl::encode_swiglu(id<MTLComputeCommandEncoder> enc,
                                     EncoderState *enc_state,
                                     const SwiGluView &view,
                                     const SwiGluBuffers &bufs) const {
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_mid_f32 = (view.output_flags & kOutputF32) != 0;
    const bool has_silu_f32 = (view.output_flags & kOutputAuxF32) != 0;
    const uint64_t inter_u = static_cast<uint64_t>(view.inter);
    SwiGluViewParams params{
        view.gate_up_bf16.offset_bytes,
        has_bf16 ? view.mid_bf16.offset_bytes : 0ull,
        has_mid_f32 ? view.mid_f32.offset_bytes : 0ull,
        has_silu_f32 ? view.silu_f32.offset_bytes : 0ull,
        view.gate_up_stride_elems != 0 ? view.gate_up_stride_elems : inter_u * 2ull,
        view.mid_stride_elems != 0 ? view.mid_stride_elems : inter_u,
        static_cast<uint32_t>(view.inter),
        view.output_flags,
        view.count,
        0u,
    };
    auto set_pso = [&](id<MTLComputePipelineState> p) {
        if (enc_state) enc_state->set_pso(enc, p);
        else [enc setComputePipelineState:p];
    };
    auto set_buf = [&](NSUInteger idx, id<MTLBuffer> b) {
        if (enc_state) enc_state->set_buf(enc, idx, b);
        else [enc setBuffer:b offset:0 atIndex:idx];
    };
    set_pso(pso_swiglu);
    set_buf(0, bufs.gate_up_bf16->impl_->mtl_buf);
    set_buf(1, has_bf16 ? bufs.mid_bf16->impl_->mtl_buf : dummy_buf);
    set_buf(2, has_mid_f32 ? bufs.mid_f32->impl_->mtl_buf : dummy_buf);
    set_buf(3, has_silu_f32 ? bufs.silu_f32->impl_->mtl_buf : dummy_buf);
    if (enc_state) enc_state->set_bytes(enc, 4, &params, sizeof(params));
    else [enc setBytes:&params length:sizeof(params) atIndex:4];
    const NSUInteger tgs = static_cast<NSUInteger>((inter_u * view.count + 255ull) / 256ull);
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Dispatcher::Impl::check_weighted_sum(const WeightedSumView &view,
                                          const WeightedSumBuffers &bufs,
                                          ComputeError &err) const {
    if (!validate_weighted_sum_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.inputs_bf16, view.inputs_bf16, "inputs_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputBf16) != 0 && !check_buf_matches(bufs.sum_bf16, view.sum_bf16, "sum_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputF32) != 0 && !check_buf_matches(bufs.sum_f32, view.sum_f32, "sum_f32", err)) {
        return false;
    }
    if ((view.output_flags & kOutputTerms) != 0 &&
        !check_buf_matches(bufs.terms_bf16, view.terms_bf16, "terms_bf16", err)) {
        return false;
    }
    return true;
}

void Dispatcher::Impl::encode_weighted_sum(id<MTLComputeCommandEncoder> enc,
                                           EncoderState *enc_state,
                                           const WeightedSumView &view,
                                           const WeightedSumBuffers &bufs) const {
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    const bool has_terms = (view.output_flags & kOutputTerms) != 0;
    const uint64_t dim_u = static_cast<uint64_t>(view.dim);
    WeightedSumViewParams params{};
    params.in_offset_bytes = view.inputs_bf16.offset_bytes;
    params.in_stride_elems = view.input_stride_elems != 0 ? view.input_stride_elems : dim_u;
    params.sum_bf16_offset_bytes = has_bf16 ? view.sum_bf16.offset_bytes : 0ull;
    params.sum_f32_offset_bytes = has_f32 ? view.sum_f32.offset_bytes : 0ull;
    params.terms_offset_bytes = has_terms ? view.terms_bf16.offset_bytes : 0ull;
    params.terms_stride_elems = has_terms ? (view.terms_stride_elems != 0 ? view.terms_stride_elems : dim_u) : 0ull;
    params.dim = static_cast<uint32_t>(view.dim);
    params.count = view.count;
    params.output_flags = view.output_flags;
    for (uint32_t t = 0; t < view.count; ++t) params.weights[t] = view.weights[t];

    auto set_pso = [&](id<MTLComputePipelineState> p) {
        if (enc_state) enc_state->set_pso(enc, p);
        else [enc setComputePipelineState:p];
    };
    auto set_buf = [&](NSUInteger idx, id<MTLBuffer> b) {
        if (enc_state) enc_state->set_buf(enc, idx, b);
        else [enc setBuffer:b offset:0 atIndex:idx];
    };
    set_pso(pso_weighted_sum);
    set_buf(0, bufs.inputs_bf16->impl_->mtl_buf);
    set_buf(1, has_bf16 ? bufs.sum_bf16->impl_->mtl_buf : dummy_buf);
    set_buf(2, has_f32 ? bufs.sum_f32->impl_->mtl_buf : dummy_buf);
    set_buf(3, has_terms ? bufs.terms_bf16->impl_->mtl_buf : dummy_buf);
    if (enc_state) enc_state->set_bytes(enc, 4, &params, sizeof(params));
    else [enc setBytes:&params length:sizeof(params) atIndex:4];
    const NSUInteger tgs = static_cast<NSUInteger>((dim_u + 255ull) / 256ull);
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

bool Dispatcher::Impl::check_combine(const CombineView &view, const CombineBuffers &bufs, ComputeError &err) const {
    if (!validate_combine_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.gate_bf16, view.gate_bf16, "gate_bf16", err) ||
        !check_buf_matches(bufs.shared_bf16, view.shared_bf16, "shared_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputBf16) != 0 &&
        (!check_buf_matches(bufs.routed_bf16, view.routed_bf16, "routed_bf16", err) ||
         !check_buf_matches(bufs.out_bf16, view.out_bf16, "out_bf16", err))) {
        return false;
    }
    if ((view.output_flags & kOutputGated) != 0 &&
        !check_buf_matches(bufs.gated_bf16, view.gated_bf16, "gated_bf16", err)) {
        return false;
    }
    if ((view.output_flags & kOutputAuxF32) != 0 && !check_buf_matches(bufs.sig_f32, view.sig_f32, "sig_f32", err)) {
        return false;
    }
    return true;
}

void Dispatcher::Impl::encode_combine(id<MTLComputeCommandEncoder> enc,
                                      EncoderState *enc_state,
                                      const CombineView &view,
                                      const CombineBuffers &bufs) const {
    const bool has_out = (view.output_flags & kOutputBf16) != 0;
    const bool has_gated = (view.output_flags & kOutputGated) != 0;
    const bool has_sig = (view.output_flags & kOutputAuxF32) != 0;
    const uint64_t dim_u = static_cast<uint64_t>(view.dim);
    MoeCombineViewParams params{};
    params.gate_offset_bytes = view.gate_bf16.offset_bytes;
    params.shared_offset_bytes = view.shared_bf16.offset_bytes;
    params.routed_offset_bytes = has_out ? view.routed_bf16.offset_bytes : 0ull;
    params.out_offset_bytes = has_out ? view.out_bf16.offset_bytes : 0ull;
    params.gated_offset_bytes = has_gated ? view.gated_bf16.offset_bytes : 0ull;
    params.sig_f32_offset_bytes = has_sig ? view.sig_f32.offset_bytes : 0ull;
    params.dim = static_cast<uint32_t>(view.dim);
    params.output_flags = view.output_flags;

    auto set_pso = [&](id<MTLComputePipelineState> p) {
        if (enc_state) enc_state->set_pso(enc, p);
        else [enc setComputePipelineState:p];
    };
    auto set_buf = [&](NSUInteger idx, id<MTLBuffer> b) {
        if (enc_state) enc_state->set_buf(enc, idx, b);
        else [enc setBuffer:b offset:0 atIndex:idx];
    };
    set_pso(pso_combine);
    set_buf(0, bufs.gate_bf16->impl_->mtl_buf);
    set_buf(1, bufs.shared_bf16->impl_->mtl_buf);
    set_buf(2, has_out ? bufs.routed_bf16->impl_->mtl_buf : dummy_buf);
    set_buf(3, has_out ? bufs.out_bf16->impl_->mtl_buf : dummy_buf);
    set_buf(4, has_gated ? bufs.gated_bf16->impl_->mtl_buf : dummy_buf);
    set_buf(5, has_sig ? bufs.sig_f32->impl_->mtl_buf : dummy_buf);
    if (enc_state) enc_state->set_bytes(enc, 6, &params, sizeof(params));
    else [enc setBytes:&params length:sizeof(params) atIndex:6];
    const NSUInteger tgs = static_cast<NSUInteger>((dim_u + 255ull) / 256ull);
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

CommandBatch::Impl *Dispatcher::Impl::open_batch(CommandBatch &batch, ComputeError &err) const {
    err = ComputeError{};
    CommandBatch::Impl *b = batch.impl_.get();
    if (!b) {
        set_err(err, "batch", "batch was not opened with begin_batch");
        return nullptr;
    }
    if (b->dispatcher_state != state) {
        set_err(err, "batch", "batch belongs to another Dispatcher");
        return nullptr;
    }
    switch (b->state) {
        case CommandBatch::Impl::State::kEncoding:
            return b;
        case CommandBatch::Impl::State::kFailed:
            set_err(err, "batch", "an earlier encode of this batch failed; begin a new batch");
            return nullptr;
        case CommandBatch::Impl::State::kInFlight:
        case CommandBatch::Impl::State::kDone:
            set_err(err, "batch", "batch was already committed");
            return nullptr;
    }
    return nullptr;
}

bool Dispatcher::begin_batch(CommandBatch &batch, ComputeError &err) const {
    err = ComputeError{};
    if (batch.in_flight()) {
        return set_err(err, "batch", "batch is in flight; wait for it before reusing it");
    }
    @autoreleasepool {
        auto b = std::make_unique<CommandBatch::Impl>();
        b->cmd = [impl_->queue commandBuffer];
        if (!b->cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        b->enc = [b->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!b->enc) return set_err(err, "command_encoder", "failed creating compute encoder");
        b->uses.reserve(32);
        b->enc_state.wave_uses.reserve(32);
        b->dispatcher_state = impl_->state;
        {
            std::lock_guard<std::mutex> lock(impl_->state->mu);
            if (impl_->state->next_submission == UINT64_MAX) {
                return set_err(err, "in_flight", "submission counter exhausted");
            }
            b->submission = impl_->state->next_submission++;
        }
        batch.impl_ = std::move(b);
        return true;
    }
}

bool Dispatcher::encode_gemv(CommandBatch &batch,
                             const ProjectionView &view,
                             const ProjectionBuffers &bufs,
                             const F11GemvVariant &f11_variant,
                             ComputeError &err) const {
    CommandBatch::Impl *b = impl_->open_batch(batch, err);
    if (!b) return false;
    F11KBindingToken f11_token = kInvalidF11KBindingToken;
    if (!impl_->check_gemv(view, bufs, f11_variant, nullptr, err, &f11_token)) {
        b->fail_encoding();
        return false;
    }
    SliceUse du[5];
    size_t dn = 0;
    du[dn++] = {view.weights, false};
    du[dn++] = {view.input, false};
    if (view.layout == WeightLayout::kF11K) du[dn++] = {view.exceptions, false};
    if ((view.output_flags & kOutputBf16) != 0) du[dn++] = {view.output_bf16, true};
    if ((view.output_flags & kOutputF32) != 0) du[dn++] = {view.output_f32, true};
    b->enc_state.prepare_wave(b->enc, du, dn);
    impl_->encode_gemv(b->enc, &b->enc_state, view, bufs, f11_variant, nullptr);
    append_recent_uses(b->uses, du, dn);
    if (view.layout == WeightLayout::kF11K) {
        b->f11_bindings.push_back(
            EncodedF11Binding{bufs.weights->impl_->f11_k_bindings, view.weights.offset_bytes, f11_token});
    }
    ++b->dispatches;
    return true;
}

bool Dispatcher::encode_gemv_f11_columns(CommandBatch &batch, const ProjectionView *const *columns, uint32_t count,
                                          const ProjectionBuffers &bufs, ComputeError &err) const {
    auto *b = impl_->open_batch(batch, err);
    if (!b) return false;
    const auto reject = [&](const char *field, const char *why) {
        b->fail_encoding();
        return set_err(err, field, why);
    };
    if (!columns || count < 2 || count > 8 || !columns[0])
        return reject("columns", "expected 2..8 views of one F11 K projection");
    const auto &v = *columns[0];
    struct Params {
        uint64_t exception_base_sub;
        uint32_t rows, k, count, flags;
        struct Column { uint64_t input, bf16, f32; } offsets[8];
    } p{};
    static_assert(sizeof(Params) == 216, "F11ColumnsParams layout");
    SliceUse uses[2 + 3 * 8] = {{v.weights, false}, {v.exceptions, false}};
    size_t n = 2;
    F11KBindingToken generation = kInvalidF11KBindingToken;
    for (uint32_t i = 0; i < count; ++i) {
        if (!columns[i]) return reject("columns", "missing projection view");
        const auto &c = *columns[i];
        if (c.layout != WeightLayout::kF11K || c.rows != v.rows || c.k != v.k ||
            c.expert_id != v.expert_id || c.physical_slot != v.physical_slot || c.output_flags != v.output_flags ||
            c.weights.offset_bytes != v.weights.offset_bytes || c.weights.length_bytes != v.weights.length_bytes ||
            c.exception_mode != v.exception_mode || c.exception_base != v.exception_base ||
            c.exception_length != v.exception_length || c.exceptions.offset_bytes != v.exceptions.offset_bytes ||
            c.exceptions.length_bytes != v.exceptions.length_bytes)
            return reject("columns", "columns must name the same F11 K projection");
        F11KBindingToken token = kInvalidF11KBindingToken;
        if (!impl_->check_gemv(c, bufs, {F11DecodeKind::kDec4Words, 0}, nullptr, err, &token)) {
            b->fail_encoding();
            return false;
        }
        if (i && token != generation) return reject("f11_binding", "projection changed during encode");
        generation = token;
        p.offsets[i] = {c.input.offset_bytes, c.output_bf16.offset_bytes, c.output_f32.offset_bytes};
        uses[n++] = {c.input, false};
        if (c.output_flags & kOutputBf16) uses[n++] = {c.output_bf16, true};
        if (c.output_flags & kOutputF32) uses[n++] = {c.output_f32, true};
    }
    if (!disjoint_writes(uses, n, err)) {
        b->fail_encoding();
        return false;
    }
    p.exception_base_sub = exception_base_sub(v.exception_mode, v.exception_base);
    p.rows = static_cast<uint32_t>(v.rows);
    p.k = static_cast<uint32_t>(v.k);
    p.count = count;
    p.flags = v.output_flags;

    id<MTLComputePipelineState> pso = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->library_mu);
        auto lib = impl_->libraries.find(kF11ColumnsLibrary);
        if (lib == impl_->libraries.end()) return reject("library", "missing kernels_f11_columns.metal");
        auto fn = lib->second.pipelines.find(f11_columns_kernel(count));
        if (fn == lib->second.pipelines.end()) return reject("kernel_function", "missing kernel for F11 columns");
        pso = fn->second;
    }
    const bool tiles = count > 4;
    const NSUInteger threads = tiles ? kF11TilesThreads : kF11ColumnsThreads;
    if (pso.maxTotalThreadsPerThreadgroup < threads) return reject("grid", "F11 columns need full SIMD groups");
    // Declare each rank separately. The gaps can hold another group's inputs or
    // outputs, and the SwiGLU between the two waves must see every gate/up write.
    auto &state = b->enc_state;
    state.prepare_wave(b->enc, uses, n);
    state.set_pso(b->enc, pso);
    state.set_buf(b->enc, 0, bufs.weights->impl_->mtl_buf, v.weights.offset_bytes);
    state.set_buf(b->enc, 1, bufs.exceptions->impl_->mtl_buf, v.exceptions.offset_bytes);
    state.set_buf(b->enc, 2, bufs.input->impl_->mtl_buf);
    state.set_buf(b->enc, 3, p.flags & kOutputBf16 ? bufs.output_bf16->impl_->mtl_buf : impl_->dummy_buf);
    state.set_buf(b->enc, 4, p.flags & kOutputF32 ? bufs.output_f32->impl_->mtl_buf : impl_->dummy_buf);
    state.set_bytes(b->enc, 5, &p, sizeof(p));
    [b->enc dispatchThreadgroups:MTLSizeMake(tiles ? (p.rows + 7) / 8 : p.rows / 4, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    append_recent_uses(b->uses, uses, n);
    b->f11_bindings.push_back({bufs.weights->impl_->f11_k_bindings, v.weights.offset_bytes, generation});
    ++b->dispatches;
    return true;
}

bool Dispatcher::encode_swiglu(CommandBatch &batch,
                               const SwiGluView &view,
                               const SwiGluBuffers &bufs,
                               ComputeError &err) const {
    CommandBatch::Impl *b = impl_->open_batch(batch, err);
    if (!b) return false;
    if (!impl_->check_swiglu(view, bufs, err)) {
        b->fail_encoding();
        return false;
    }
    SliceUse du[4];
    size_t dn = 0;
    du[dn++] = {view.gate_up_bf16, false};
    if ((view.output_flags & kOutputBf16) != 0) du[dn++] = {view.mid_bf16, true};
    if ((view.output_flags & kOutputF32) != 0) du[dn++] = {view.mid_f32, true};
    if ((view.output_flags & kOutputAuxF32) != 0) du[dn++] = {view.silu_f32, true};
    b->enc_state.prepare_wave(b->enc, du, dn);
    impl_->encode_swiglu(b->enc, &b->enc_state, view, bufs);
    append_recent_uses(b->uses, du, dn);
    ++b->dispatches;
    return true;
}

bool Dispatcher::encode_weighted_sum(CommandBatch &batch,
                                     const WeightedSumView &view,
                                     const WeightedSumBuffers &bufs,
                                     ComputeError &err) const {
    CommandBatch::Impl *b = impl_->open_batch(batch, err);
    if (!b) return false;
    if (!impl_->check_weighted_sum(view, bufs, err)) {
        b->fail_encoding();
        return false;
    }
    SliceUse du[4];
    size_t dn = 0;
    du[dn++] = {view.inputs_bf16, false};
    if ((view.output_flags & kOutputBf16) != 0) du[dn++] = {view.sum_bf16, true};
    if ((view.output_flags & kOutputF32) != 0) du[dn++] = {view.sum_f32, true};
    if ((view.output_flags & kOutputTerms) != 0) du[dn++] = {view.terms_bf16, true};
    b->enc_state.prepare_wave(b->enc, du, dn);
    impl_->encode_weighted_sum(b->enc, &b->enc_state, view, bufs);
    append_recent_uses(b->uses, du, dn);
    ++b->dispatches;
    return true;
}

bool Dispatcher::encode_combine(CommandBatch &batch,
                                const CombineView &view,
                                const CombineBuffers &bufs,
                                ComputeError &err) const {
    CommandBatch::Impl *b = impl_->open_batch(batch, err);
    if (!b) return false;
    if (!impl_->check_combine(view, bufs, err)) {
        b->fail_encoding();
        return false;
    }
    SliceUse du[6];
    size_t dn = 0;
    du[dn++] = {view.gate_bf16, false};
    du[dn++] = {view.shared_bf16, false};
    if ((view.output_flags & kOutputBf16) != 0) {
        du[dn++] = {view.routed_bf16, false};
        du[dn++] = {view.out_bf16, true};
    }
    if ((view.output_flags & kOutputGated) != 0) du[dn++] = {view.gated_bf16, true};
    if ((view.output_flags & kOutputAuxF32) != 0) du[dn++] = {view.sig_f32, true};
    b->enc_state.prepare_wave(b->enc, du, dn);
    impl_->encode_combine(b->enc, &b->enc_state, view, bufs);
    append_recent_uses(b->uses, du, dn);
    ++b->dispatches;
    return true;
}

bool Dispatcher::load_library(const std::string &name, const std::string &path, ComputeError &err) {
    err = {};
    if (name.empty()) return set_err(err, "library", "empty library name");
    std::string source;
    if (!read_file_string(path, source, "library", err)) return false;
    @autoreleasepool {
        NSString *src = [[NSString alloc] initWithBytes:source.data() length:source.size()
                                               encoding:NSUTF8StringEncoding];
        if (!src || !src.length) return set_err(err, "library", "expected nonempty UTF-8 source");
        NSError *error = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:impl_->options error:&error];
        if (!lib) return set_err(err, "compile", error ? error.localizedDescription.UTF8String : "MSL error");
        Impl::Auxiliary aux;
        aux.hash = sha256_bytes_hex(source);
        // A forward groups columns only when two positions route to the same expert. Refuse an
        // unusable source here, or the model opens and fails at its first repeated route.
        const bool f11_columns = name == kF11ColumnsLibrary;
        const NSUInteger min_threads = f11_columns ? kF11TilesThreads : 1;
        for (NSString *fn in lib.functionNames) {
            uint32_t width = 0, limit = 0;
            if (!make_checked_pso(impl_->device, lib, fn, min_threads, 32, aux.pipelines[fn.UTF8String],
                                  width, limit, err)) return false;
        }
        if (aux.pipelines.empty()) return set_err(err, "library", "no kernels");
        for (uint32_t n = 4; f11_columns && n <= 8; ++n)
            if (!aux.pipelines.count(f11_columns_kernel(n)))
                return set_err(err, "kernel_function", "missing Metal kernel: " + f11_columns_kernel(n));
        std::lock_guard<std::mutex> lock(impl_->library_mu);
        if (!impl_->libraries.emplace(name, std::move(aux)).second)
            return set_err(err, "library", "duplicate library name");
        return true;
    }
}

std::string Dispatcher::library_sha256(const std::string &name) const {
    std::lock_guard<std::mutex> lock(impl_->library_mu);
    auto it = impl_->libraries.find(name);
    return it == impl_->libraries.end() ? "" : it->second.hash;
}

bool Dispatcher::encode_kernel(CommandBatch &batch, const std::string &library, const std::string &function,
                               const KernelBuffer *buffers, size_t count, const void *params, size_t param_bytes,
                               KernelGrid grid, ComputeError &err) const {
    auto *b = impl_->open_batch(batch, err);
    if (!b) return false;
    auto reject = [&](const char *field, const char *why) {
        b->fail_encoding();
        return set_err(err, field, why);
    };
    id<MTLComputePipelineState> pso = nil;
    {
        std::lock_guard<std::mutex> lock(impl_->library_mu);
        auto lib = impl_->libraries.find(library);
        if (lib == impl_->libraries.end()) return reject("library", "unknown library");
        auto fn = lib->second.pipelines.find(function);
        if (fn == lib->second.pipelines.end()) return reject("kernel_function", "unknown kernel");
        pso = fn->second;
    }
    if (!grid.groups || !grid.threads_per_group || grid.threads_per_group > pso.maxTotalThreadsPerThreadgroup ||
        grid.groups > UINT32_MAX / grid.threads_per_group)
        return reject("grid", "invalid dispatch dimensions");
    if (!buffers || !count || count > (param_bytes ? 30u : 31u) || param_bytes >= 4096 ||
        bool(params) != bool(param_bytes))
        return reject("arguments", "invalid buffer count or inline parameters");
    SliceUse uses[31];
    for (size_t i = 0; i < count; ++i) {
        const auto &arg = buffers[i];
        const auto &s = arg.slice;
        if (!impl_->check_buf_matches(arg.buffer, s, "buffer", err) ||
            !validate_buffer_slice(s, 1, 4, "buffer", err)) {
            b->fail_encoding();
            return false;
        }
        uses[i] = {s, arg.write};
    }
    if (!disjoint_writes(uses, count, err)) {
        b->fail_encoding();
        return false;
    }
    auto &state = b->enc_state;
    state.prepare_wave(b->enc, uses, count);
    state.set_pso(b->enc, pso);
    for (size_t i = 0; i < count; ++i)
        state.set_buf(b->enc, i, buffers[i].buffer->impl_->mtl_buf, buffers[i].slice.offset_bytes);
    if (param_bytes) state.set_bytes(b->enc, count, params, param_bytes);
    [b->enc dispatchThreadgroups:MTLSizeMake(grid.groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(grid.threads_per_group, 1, 1)];
    append_recent_uses(b->uses, uses, count);
    ++b->dispatches;
    return true;
}

bool Dispatcher::commit(CommandBatch &batch, ComputeError &err) const {
    return impl_->commit(batch, nullptr, false, err);
}

bool Dispatcher::commit_early(CommandBatch &batch, ComputeError &err) const {
    return impl_->commit(batch, nullptr, true, err);
}

bool Dispatcher::commit_after(CommandBatch &batch, const CommandBatch &early, ComputeError &err) const {
    const CommandBatch::Impl *e = early.impl_.get();
    if (!e || e->dispatcher_state != impl_->state) return set_err(err, "batch", "the early batch belongs to another Dispatcher");
    return impl_->commit(batch, early.in_flight() ? e : nullptr, false, err);
}

bool Dispatcher::Impl::commit(CommandBatch &batch, const CommandBatch::Impl *after, bool early, ComputeError &err) const {
    CommandBatch::Impl *b = open_batch(batch, err);
    if (!b) return false;
    if (b->dispatches == 0) {
        return set_err(err, "batch", "batch has no dispatch to commit");
    }
    bool binding_failed = false;
    {
        std::lock_guard<std::mutex> lock(b->dispatcher_state->mu);
        if (!verify_f11_bindings_locked(b->f11_bindings, err)) {
            binding_failed = true;
        } else if (!b->dispatcher_state->ledger.admit(b->submission, b->uses, err, after ? after->submission : 0)) {
            return false;
        }
    }
    if (binding_failed) {
        b->fail_encoding();
        return false;
    }
    [b->enc endEncoding];
    b->enc = nil;
    b->early = early;
    if (after) b->after = after->cmd;
    if (early && warm) {
        // No batch outlives its Dispatcher, and waitUntilCompleted returns after the handlers.
        KeepWarm *fillers = warm.get();
        fillers->running();
        [b->cmd addCompletedHandler:^(id<MTLCommandBuffer> done) { fillers->ended(done.GPUEndTime); }];
    }
    b->state = CommandBatch::Impl::State::kInFlight;
    b->committed_at = std::chrono::steady_clock::now();
    b->commit_seconds = host_seconds();
    [b->cmd commit];
    return true;
}

bool Dispatcher::wait(CommandBatch &batch, GemvTiming &timing, ComputeError &err) const {
    timing = GemvTiming{};
    err = ComputeError{};
    CommandBatch::Impl *b = batch.impl_.get();
    if (!b) {
        return set_err(err, "batch", "batch is not in flight; commit it first");
    }
    if (b->dispatcher_state != impl_->state) {
        return set_err(err, "batch", "batch belongs to another Dispatcher");
    }
    if (b->state != CommandBatch::Impl::State::kInFlight) {
        return set_err(err, "batch", "batch is not in flight; commit it first");
    }
    [b->cmd waitUntilCompleted];
    const auto done_at = std::chrono::steady_clock::now();
    const double done_seconds = host_seconds();
    const bool succeeded = b->cmd.status == MTLCommandBufferStatusCompleted && b->cmd.error == nil;
    {
        std::lock_guard<std::mutex> lock(b->dispatcher_state->mu);
        b->dispatcher_state->ledger.release(b->submission);
        if (succeeded) {
            const double start = b->cmd.GPUStartTime, end = b->cmd.GPUEndTime;
            WaitStats &w = b->dispatcher_state->waits;
            // The thread waits for other things while an early batch runs, so its times are no gaps.
            // A batch behind one can start at its end at the soonest.
            if (!b->early) {
                ++w.submissions;
                w.gpu += end - start;
                w.commit_to_start += b->after ? std::max(0.0, start - std::max(b->commit_seconds, double(b->after.GPUEndTime)))
                                              : start - b->commit_seconds;
                w.end_to_cpu += done_seconds - end;
            }
            b->dispatcher_state->last_gpu_end = std::max(b->dispatcher_state->last_gpu_end, end);
        }
    }
    b->state = CommandBatch::Impl::State::kDone;
    if (!succeeded) {
        return set_err(err, "command_batch",
                       b->cmd.error ? b->cmd.error.localizedDescription.UTF8String : "Metal command buffer failed");
    }
    timing.dispatches = b->dispatches;
    timing.wall_seconds = std::chrono::duration<double>(done_at - b->committed_at).count();
    timing.gpu_seconds = b->cmd.GPUEndTime - b->cmd.GPUStartTime;
    timing.end_seconds = b->cmd.GPUEndTime - b->commit_seconds;
    return true;
}

void Dispatcher::start_keep_warm() {
    if (impl_->warm) return;
    try {
        // On a queue of its own, so that an error of a filler cannot reach the engine's submissions.
        impl_->warm = std::make_unique<KeepWarm>(impl_->device, [impl_->device newCommandQueue]);
    } catch (const std::exception &e) {
        fprintf(stderr, "[metal-warm] off: %s\n", e.what());
    }
}

void Dispatcher::keep_warm(bool on) const {
    if (!impl_->warm) return;
    double last_end = 0.0;
    if (on) {
        std::lock_guard<std::mutex> lock(impl_->state->mu);
        last_end = impl_->state->last_gpu_end;
    }
    impl_->warm->set(on, last_end);
}

bool Dispatcher::run_swiglu(const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const {
    CommandBatch batch;
    GemvTiming timing;
    return begin_batch(batch, err) && encode_swiglu(batch, view, bufs, err) && commit(batch, err) &&
           wait(batch, timing, err);
}

bool Dispatcher::run_weighted_sum(const WeightedSumView &view,
                                  const WeightedSumBuffers &bufs,
                                  ComputeError &err) const {
    CommandBatch batch;
    GemvTiming timing;
    return begin_batch(batch, err) && encode_weighted_sum(batch, view, bufs, err) && commit(batch, err) &&
           wait(batch, timing, err);
}

bool Dispatcher::run_combine(const CombineView &view, const CombineBuffers &bufs, ComputeError &err) const {
    CommandBatch batch;
    GemvTiming timing;
    return begin_batch(batch, err) && encode_combine(batch, view, bufs, err) && commit(batch, err) &&
           wait(batch, timing, err);
}

bool Dispatcher::run_control_f11_decode(const DeviceBuffer &rebased_w,
                                        const DeviceBuffer &exc,
                                        const DeviceBuffer &out_bf16,
                                        int32_t rows,
                                        int32_t k,
                                        uint64_t exc_bytes,
                                        ComputeError &err) const {
    if (!has_control_kernels()) {
        return set_err(err, "controls", "control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported control F11 decode shape");
    }
    const uint64_t w_need = f11::expert_block_bytes(rows, k);
    const uint64_t out_need = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * 2ull;
    uint64_t exc_need = 0;
    if (!control_exc_need(exc_bytes, exc_need, err)) {
        return false;
    }
    if (!rebased_w.valid() || rebased_w.bytes() < w_need ||
        !exc.valid() || exc.bytes() < exc_need ||
        !out_bf16.valid() || out_bf16.bytes() < out_need) {
        return set_err(err, "buffers", "control decode buffer invalid or undersized");
    }
    if (!impl_->check_buf_owner(rebased_w, "buffers", err) ||
        !impl_->check_buf_owner(exc, "buffers", err) ||
        !impl_->check_buf_owner(out_bf16, "buffers", err)) {
        return false;
    }
    InFlightLease lease;
    if (!impl_->admit_sync(
            {{rebased_w.slice(0, w_need), false}, {exc.slice(0, exc_need), false}, {out_bf16.slice(0, out_need), true}},
            lease, err)) {
        return false;
    }
    @autoreleasepool {
        ControlF11DecParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(k)};
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_control_f11_decode];
        [enc setBuffer:rebased_w.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:exc.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:out_bf16.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) * 8ull + 127ull) / 128ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "control_f11_decode_k", err);
    }
}

bool Dispatcher::run_control_gemv_bf16(const DeviceBuffer &w_bf16,
                                       const DeviceBuffer &x_f32,
                                       const DeviceBuffer &y_f32,
                                       int32_t rows,
                                       int32_t k,
                                       ComputeError &err) const {
    if (!has_control_kernels()) {
        return set_err(err, "controls", "control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported control BF16 GEMV shape");
    }
    const uint64_t w_need = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * 2ull;
    const uint64_t x_need = static_cast<uint64_t>(k) * 4ull;
    const uint64_t y_need = static_cast<uint64_t>(rows) * 4ull;
    if (!w_bf16.valid() || w_bf16.bytes() < w_need ||
        !x_f32.valid() || x_f32.bytes() < x_need ||
        !y_f32.valid() || y_f32.bytes() < y_need) {
        return set_err(err, "buffers", "control BF16 GEMV buffer invalid or undersized");
    }
    if (!impl_->check_buf_owner(w_bf16, "buffers", err) ||
        !impl_->check_buf_owner(x_f32, "buffers", err) ||
        !impl_->check_buf_owner(y_f32, "buffers", err)) {
        return false;
    }
    InFlightLease lease;
    if (!impl_->admit_sync(
            {{w_bf16.slice(0, w_need), false}, {x_f32.slice(0, x_need), false}, {y_f32.slice(0, y_need), true}},
            lease, err)) {
        return false;
    }
    @autoreleasepool {
        ControlGemvParams p{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            static_cast<uint32_t>(rows) * static_cast<uint32_t>(k),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_control_gemv_bf16];
        [enc setBuffer:w_bf16.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:x_f32.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:y_f32.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) + 15ull) / 16ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "control_gemv_bf16_k", err);
    }
}

bool Dispatcher::run_control_gemv_f11(const DeviceBuffer &w_f11,
                                      const DeviceBuffer &exc,
                                      const DeviceBuffer &x_f32,
                                      const DeviceBuffer &y_f32,
                                      int32_t rows,
                                      int32_t k,
                                      uint64_t exc_bytes,
                                      ComputeError &err) const {
    if (!has_control_kernels()) {
        return set_err(err, "controls", "control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported control F11 GEMV shape");
    }
    const uint64_t w_need = f11::expert_block_bytes(rows, k);
    const uint64_t x_need = static_cast<uint64_t>(k) * 4ull;
    const uint64_t y_need = static_cast<uint64_t>(rows) * 4ull;
    uint64_t exc_need = 0;
    if (!control_exc_need(exc_bytes, exc_need, err)) {
        return false;
    }
    if (!w_f11.valid() || w_f11.bytes() < w_need ||
        !exc.valid() || exc.bytes() < exc_need ||
        !x_f32.valid() || x_f32.bytes() < x_need ||
        !y_f32.valid() || y_f32.bytes() < y_need) {
        return set_err(err, "buffers", "control F11 GEMV buffer invalid or undersized");
    }
    if (!impl_->check_buf_owner(w_f11, "buffers", err) ||
        !impl_->check_buf_owner(exc, "buffers", err) ||
        !impl_->check_buf_owner(x_f32, "buffers", err) ||
        !impl_->check_buf_owner(y_f32, "buffers", err)) {
        return false;
    }
    InFlightLease lease;
    if (!impl_->admit_sync({{w_f11.slice(0, w_need), false},
                            {exc.slice(0, exc_need), false},
                            {x_f32.slice(0, x_need), false},
                            {y_f32.slice(0, y_need), true}},
                           lease, err)) {
        return false;
    }
    @autoreleasepool {
        ControlF11GemvParams p{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            static_cast<uint32_t>(w_need),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_control_gemv_f11];
        [enc setBuffer:w_f11.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:exc.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:x_f32.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBuffer:y_f32.impl_->mtl_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) + 15ull) / 16ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "control_gemv_f11_k", err);
    }
}

}  // namespace stbl::metal::compute
