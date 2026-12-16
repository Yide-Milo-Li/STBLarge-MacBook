#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

using StblMTLBuffer = id<MTLBuffer>;

#include "metal/compute/dispatcher.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#include "core/f11_format.h"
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
    uint32_t reserved0;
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

struct GemvF11ScalarViewParams {
    uint64_t w_offset_bytes;
    uint64_t exc_offset_bytes;
    uint64_t x_offset_bytes;
    uint64_t y_bf16_offset_bytes;
    uint64_t y_f32_offset_bytes;
    uint64_t exc_base_sub;
    uint32_t rows;
    uint32_t k;
    uint32_t output_flags;
    uint32_t reserved;
};
static_assert(sizeof(GemvF11ScalarViewParams) == 64, "GemvF11ScalarViewParams layout");

struct SwiGluViewParams {
    uint64_t gu_offset_bytes;
    uint64_t mid_bf16_offset_bytes;
    uint64_t mid_f32_offset_bytes;
    uint64_t silu_f32_offset_bytes;
    uint32_t inter;
    uint32_t output_flags;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(SwiGluViewParams) == 48, "SwiGluViewParams layout");

struct Phase0GemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t batch_stride_elems;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct Phase0F11GemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t expert_bytes;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct Phase0F11DecParams {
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

bool check_buf_matches(const DeviceBuffer *buf, const BufferSlice &slice, const char *field, ComputeError &err) {
    if (!buf || !buf->valid()) {
        return set_err(err, field, "null or invalid DeviceBuffer");
    }
    if (buf->id() != slice.buffer_id || buf->bytes() != slice.buffer_bytes) {
        return set_err(err, field, "DeviceBuffer identity or size does not match view BufferSlice");
    }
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

}  // namespace

struct DeviceBuffer::Impl {
    StblMTLBuffer mtl_buf = nil;
    uint64_t length = 0;
    F11KBindingTable f11_k_bindings;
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

struct Dispatcher::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLLibrary> phase0_library = nil;
    id<MTLBuffer> dummy_buf = nil;

    id<MTLComputePipelineState> pso_f11_decode = nil;
    id<MTLComputePipelineState> pso_gemv_bf16 = nil;
    id<MTLComputePipelineState> pso_gemv_f11_scalar = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;

    id<MTLComputePipelineState> pso_phase0_f11_decode = nil;
    id<MTLComputePipelineState> pso_phase0_gemv_bf16 = nil;
    id<MTLComputePipelineState> pso_phase0_gemv_f11 = nil;

    DeviceCapabilities caps;
    CompilerSettings settings;
};

Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;

bool Dispatcher::create(const std::string &kernels_path,
                        const std::string &phase0_kernels_path,
                        std::unique_ptr<Dispatcher> &out,
                        ComputeError &err) {
    out.reset();
    err = ComputeError{};
    @autoreleasepool {
        std::string kernel_src;
        if (!read_file_string(kernels_path, kernel_src, "kernels_path", err)) {
            return false;
        }
        std::string phase0_src;
        if (!phase0_kernels_path.empty()) {
            if (!read_file_string(phase0_kernels_path, phase0_src, "phase0_kernels_path", err)) {
                return false;
            }
            // A named but empty file would otherwise read as "no controls requested".
            if (phase0_src.empty()) {
                return set_err(err, "phase0_kernels_path", "Phase 0 kernel source is empty: " + phase0_kernels_path);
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

        impl->settings.kernel_sha256 = sha256_bytes_hex(kernel_src);
        if (!phase0_src.empty()) {
            impl->settings.phase0_kernel_sha256 = sha256_bytes_hex(phase0_src);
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
            !check_pso(@"gemv_bf16_k_view", 128, impl->pso_gemv_bf16) ||
            !check_pso(@"gemv_f11_k_scalar_view", 128, impl->pso_gemv_f11_scalar) ||
            !check_pso(@"swiglu_bf16_view", 256, impl->pso_swiglu)) {
            return false;
        }

        if (!phase0_src.empty()) {
            NSString *ns_p0 = [[NSString alloc] initWithBytes:phase0_src.data()
                                                       length:phase0_src.size()
                                                     encoding:NSUTF8StringEncoding];
            if (!ns_p0) {
                return set_err(err, "phase0_kernels_path", "phase0 kernel source is not valid UTF-8");
            }
            impl->phase0_library = [device newLibraryWithSource:ns_p0 options:opts error:&ns_err];
            if (!impl->phase0_library) {
                return set_err(err, "phase0_compile",
                               std::string("Phase 0 MSL 3.2 compilation failed: ") +
                                   (ns_err ? ns_err.localizedDescription.UTF8String : "unknown"));
            }
            auto check_p0 = [&](NSString *name, id<MTLComputePipelineState> __strong &dst) -> bool {
                uint32_t w = 0, m = 0;
                if (!make_checked_pso(device, impl->phase0_library, name, 128, 32u, dst, w, m, err)) {
                    return false;
                }
                if (m < max_tg) max_tg = m;
                return true;
            };
            if (!check_p0(@"f11_decode_k", impl->pso_phase0_f11_decode) ||
                !check_p0(@"gemv_bf16_k", impl->pso_phase0_gemv_bf16) ||
                !check_p0(@"gemv_f11_k", impl->pso_phase0_gemv_f11)) {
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

bool Dispatcher::has_phase0_controls() const {
    return impl_->phase0_library != nil;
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
        out.impl_ = std::move(b_impl);
        return true;
    }
}

bool Dispatcher::bind_f11_k_block(DeviceBuffer &weights, const F11KBinding &binding, ComputeError &err) const {
    err = ComputeError{};
    if (!weights.valid()) {
        return set_err(err, "weights", "null or invalid DeviceBuffer");
    }
    return weights.impl_->f11_k_bindings.bind(static_cast<const uint8_t *>(weights.contents()),
                                              weights.bytes(), binding, err);
}

bool Dispatcher::run_f11_decode(const DecodeView &view, const DecodeBuffers &bufs, ComputeError &err) const {
    if (!validate_decode_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.weights, view.weights, "weights", err) ||
        !check_buf_matches(bufs.exceptions, view.exceptions, "exceptions", err) ||
        !check_buf_matches(bufs.output_bf16, view.output_bf16, "output_bf16", err)) {
        return false;
    }
    if (!bufs.weights->impl_->f11_k_bindings.match(view.weights, view.rows, view.k,
                                                   view.exception_base, view.exception_length, err)) {
        return false;
    }

    @autoreleasepool {
        const uint64_t exc_sub =
            (view.exception_mode == ExceptionBindingMode::kBoundedWindow) ? view.exception_base : 0ull;
        F11DecodeViewParams params{
            view.weights.offset_bytes,
            view.exceptions.offset_bytes,
            view.output_bf16.offset_bytes,
            exc_sub,
            static_cast<uint32_t>(view.rows),
            static_cast<uint32_t>(view.k),
            0u,
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");

        [enc setComputePipelineState:impl_->pso_f11_decode];
        [enc setBuffer:bufs.weights->impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:bufs.exceptions->impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:bufs.output_bf16->impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(view.rows) * 8ull + 127ull) / 128ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "f11_decode_k_view", err);
    }
}

bool Dispatcher::run_gemv(const ProjectionView &view, const ProjectionBuffers &bufs, ComputeError &err) const {
    if (!validate_projection_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.weights, view.weights, "weights", err) ||
        !check_buf_matches(bufs.input, view.input, "input", err)) {
        return false;
    }
    if (view.layout == WeightLayout::kF11K &&
        (!check_buf_matches(bufs.exceptions, view.exceptions, "exceptions", err) ||
         !bufs.weights->impl_->f11_k_bindings.match(view.weights, view.rows, view.k,
                                                    view.exception_base, view.exception_length, err))) {
        return false;
    }
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_f32 = (view.output_flags & kOutputF32) != 0;
    if (has_bf16 && !check_buf_matches(bufs.output_bf16, view.output_bf16, "output_bf16", err)) {
        return false;
    }
    if (has_f32 && !check_buf_matches(bufs.output_f32, view.output_f32, "output_f32", err)) {
        return false;
    }

    @autoreleasepool {
        id<MTLBuffer> y16_buf = has_bf16 ? bufs.output_bf16->impl_->mtl_buf : impl_->dummy_buf;
        id<MTLBuffer> y32_buf = has_f32 ? bufs.output_f32->impl_->mtl_buf : impl_->dummy_buf;
        const uint64_t y16_off = has_bf16 ? view.output_bf16.offset_bytes : 0ull;
        const uint64_t y32_off = has_f32 ? view.output_f32.offset_bytes : 0ull;

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");

        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(view.rows) + 15ull) / 16ull);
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
            [enc setComputePipelineState:impl_->pso_gemv_bf16];
            [enc setBuffer:bufs.weights->impl_->mtl_buf offset:0 atIndex:0];
            [enc setBuffer:bufs.input->impl_->mtl_buf offset:0 atIndex:1];
            [enc setBuffer:y16_buf offset:0 atIndex:2];
            [enc setBuffer:y32_buf offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return wait_and_check_cmd(cmd, "gemv_bf16_k_view", err);
        } else {
            const uint64_t exc_sub =
                (view.exception_mode == ExceptionBindingMode::kBoundedWindow) ? view.exception_base : 0ull;
            GemvF11ScalarViewParams params{
                view.weights.offset_bytes,
                view.exceptions.offset_bytes,
                view.input.offset_bytes,
                y16_off,
                y32_off,
                exc_sub,
                static_cast<uint32_t>(view.rows),
                static_cast<uint32_t>(view.k),
                view.output_flags,
                0u,
            };
            [enc setComputePipelineState:impl_->pso_gemv_f11_scalar];
            [enc setBuffer:bufs.weights->impl_->mtl_buf offset:0 atIndex:0];
            [enc setBuffer:bufs.exceptions->impl_->mtl_buf offset:0 atIndex:1];
            [enc setBuffer:bufs.input->impl_->mtl_buf offset:0 atIndex:2];
            [enc setBuffer:y16_buf offset:0 atIndex:3];
            [enc setBuffer:y32_buf offset:0 atIndex:4];
            [enc setBytes:&params length:sizeof(params) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            return wait_and_check_cmd(cmd, "gemv_f11_k_scalar_view", err);
        }
    }
}

bool Dispatcher::run_swiglu(const SwiGluView &view, const SwiGluBuffers &bufs, ComputeError &err) const {
    if (!validate_swiglu_view(view, err)) {
        return false;
    }
    if (!check_buf_matches(bufs.gate_up_bf16, view.gate_up_bf16, "gate_up_bf16", err)) {
        return false;
    }
    const bool has_bf16 = (view.output_flags & kOutputBf16) != 0;
    const bool has_mid_f32 = (view.output_flags & kOutputF32) != 0;
    const bool has_silu_f32 = (view.output_flags & kOutputAuxF32) != 0;

    if (has_bf16 && !check_buf_matches(bufs.mid_bf16, view.mid_bf16, "mid_bf16", err)) return false;
    if (has_mid_f32 && !check_buf_matches(bufs.mid_f32, view.mid_f32, "mid_f32", err)) return false;
    if (has_silu_f32 && !check_buf_matches(bufs.silu_f32, view.silu_f32, "silu_f32", err)) return false;

    @autoreleasepool {
        SwiGluViewParams params{
            view.gate_up_bf16.offset_bytes,
            has_bf16 ? view.mid_bf16.offset_bytes : 0ull,
            has_mid_f32 ? view.mid_f32.offset_bytes : 0ull,
            has_silu_f32 ? view.silu_f32.offset_bytes : 0ull,
            static_cast<uint32_t>(view.inter),
            view.output_flags,
            0u,
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) return set_err(err, "command_buffer", "failed creating command buffer");
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return set_err(err, "command_encoder", "failed creating compute encoder");

        [enc setComputePipelineState:impl_->pso_swiglu];
        [enc setBuffer:bufs.gate_up_bf16->impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:(has_bf16 ? bufs.mid_bf16->impl_->mtl_buf : impl_->dummy_buf) offset:0 atIndex:1];
        [enc setBuffer:(has_mid_f32 ? bufs.mid_f32->impl_->mtl_buf : impl_->dummy_buf) offset:0 atIndex:2];
        [enc setBuffer:(has_silu_f32 ? bufs.silu_f32->impl_->mtl_buf : impl_->dummy_buf) offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(view.inter) + 255ull) / 256ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "swiglu_bf16_view", err);
    }
}

bool Dispatcher::run_phase0_f11_decode(const DeviceBuffer &rebased_w,
                                       const DeviceBuffer &exc,
                                       const DeviceBuffer &out_bf16,
                                       int32_t rows,
                                       int32_t k,
                                       uint64_t exc_bytes,
                                       ComputeError &err) const {
    if (!has_phase0_controls()) {
        return set_err(err, "phase0", "Phase 0 control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported Phase 0 F11 decode shape");
    }
    const uint64_t w_need = f11::expert_block_bytes(rows, k);
    const uint64_t out_need = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * 2ull;
    const uint64_t exc_need = std::max(exc_bytes + f11::kSlack, (exc_bytes & ~3ull) + 8ull);
    if (!rebased_w.valid() || rebased_w.bytes() < w_need ||
        !exc.valid() || exc.bytes() < exc_need ||
        !out_bf16.valid() || out_bf16.bytes() < out_need) {
        return set_err(err, "buffers", "Phase 0 decode buffer invalid or undersized");
    }
    @autoreleasepool {
        Phase0F11DecParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(k)};
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_phase0_f11_decode];
        [enc setBuffer:rebased_w.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:exc.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:out_bf16.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) * 8ull + 127ull) / 128ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "phase0_f11_decode_k", err);
    }
}

bool Dispatcher::run_phase0_gemv_bf16(const DeviceBuffer &w_bf16,
                                      const DeviceBuffer &x_f32,
                                      const DeviceBuffer &y_f32,
                                      int32_t rows,
                                      int32_t k,
                                      ComputeError &err) const {
    if (!has_phase0_controls()) {
        return set_err(err, "phase0", "Phase 0 control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported Phase 0 BF16 GEMV shape");
    }
    const uint64_t w_need = static_cast<uint64_t>(rows) * static_cast<uint64_t>(k) * 2ull;
    const uint64_t x_need = static_cast<uint64_t>(k) * 4ull;
    const uint64_t y_need = static_cast<uint64_t>(rows) * 4ull;
    if (!w_bf16.valid() || w_bf16.bytes() < w_need ||
        !x_f32.valid() || x_f32.bytes() < x_need ||
        !y_f32.valid() || y_f32.bytes() < y_need) {
        return set_err(err, "buffers", "Phase 0 BF16 GEMV buffer invalid or undersized");
    }
    @autoreleasepool {
        Phase0GemvParams p{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            static_cast<uint32_t>(rows) * static_cast<uint32_t>(k),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_phase0_gemv_bf16];
        [enc setBuffer:w_bf16.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:x_f32.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:y_f32.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) + 15ull) / 16ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "phase0_gemv_bf16_k", err);
    }
}

bool Dispatcher::run_phase0_gemv_f11(const DeviceBuffer &w_f11,
                                     const DeviceBuffer &exc,
                                     const DeviceBuffer &x_f32,
                                     const DeviceBuffer &y_f32,
                                     int32_t rows,
                                     int32_t k,
                                     uint64_t exc_bytes,
                                     ComputeError &err) const {
    if (!has_phase0_controls()) {
        return set_err(err, "phase0", "Phase 0 control pipelines are not initialized");
    }
    if (rows < 4 || (rows % 4) != 0 || k < 512 || (k % 512) != 0) {
        return set_err(err, "shape", "unsupported Phase 0 F11 GEMV shape");
    }
    const uint64_t w_need = f11::expert_block_bytes(rows, k);
    const uint64_t x_need = static_cast<uint64_t>(k) * 4ull;
    const uint64_t y_need = static_cast<uint64_t>(rows) * 4ull;
    const uint64_t exc_need = std::max(exc_bytes + f11::kSlack, (exc_bytes & ~3ull) + 8ull);
    if (!w_f11.valid() || w_f11.bytes() < w_need ||
        !exc.valid() || exc.bytes() < exc_need ||
        !x_f32.valid() || x_f32.bytes() < x_need ||
        !y_f32.valid() || y_f32.bytes() < y_need) {
        return set_err(err, "buffers", "Phase 0 F11 GEMV buffer invalid or undersized");
    }
    @autoreleasepool {
        Phase0F11GemvParams p{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            static_cast<uint32_t>(w_need),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(k),
            0u,
        };
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_phase0_gemv_f11];
        [enc setBuffer:w_f11.impl_->mtl_buf offset:0 atIndex:0];
        [enc setBuffer:exc.impl_->mtl_buf offset:0 atIndex:1];
        [enc setBuffer:x_f32.impl_->mtl_buf offset:0 atIndex:2];
        [enc setBuffer:y_f32.impl_->mtl_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const NSUInteger tgs = static_cast<NSUInteger>((static_cast<uint64_t>(rows) + 15ull) / 16ull);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return wait_and_check_cmd(cmd, "phase0_gemv_f11_k", err);
    }
}

}  // namespace stbl::metal::compute
