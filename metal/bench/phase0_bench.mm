// Phase 0 Hardware Characterization Benchmark for STBLarge on Apple Silicon (Metal).
// Focus: Original-precision BF16 + lossless F11 (stbl/core/f11_format.h) + SSD streaming
// targeting Qwen4-35B-A3B on unified memory Macs.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <mach/mach.h>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "core/f11_format.h"

namespace {

// -----------------------------------------------------------------------------
// Timing, Statistics, and PRNG Utilities
// -----------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

double sec_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x9e3779b97f4a7c15ULL) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct Stats {
    double min_v = 0, p50 = 0, p95 = 0, p99 = 0, max_v = 0, mean = 0;
};

Stats compute_stats(std::vector<double> vals) {
    Stats s;
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    s.min_v = vals.front();
    s.max_v = vals.back();
    s.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(n);
    auto pct = [&](double p) {
        const double idx = p * static_cast<double>(n - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(n - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    return s;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t ulp_diff_f32(float a, float b) {
    uint32_t ua = 0, ub = 0;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    if (ua == ub) return 0;
    if ((ua >> 31) != (ub >> 31)) {
        // Handle +0.0 vs -0.0
        if ((ua & 0x7fffffffu) == 0 && (ub & 0x7fffffffu) == 0) return 0;
        return 0xffffffffu;
    }
    return ua > ub ? (ua - ub) : (ub - ua);
}

// Generate realistic LLM weight BF16 patterns with configurable outlier probability.
// Outlier exponents strictly avoid the normal band [118..124] so outlier_prob accurately
// controls exception density and fallback testing.
uint16_t gen_weight_bf16(SplitMix64& rng, double outlier_prob) {
    const uint64_t r = rng.next();
    const uint16_t sign = static_cast<uint16_t>((r >> 63) & 1u);
    const uint16_t mant = static_cast<uint16_t>((r >> 56) & 0x7fu);
    uint16_t exp_b = 0;
    if (rng.uniform01() < outlier_prob) {
        // 21 exponents outside [118..124]: 0..9 -> [108..117], 10..20 -> [125..135]
        const uint32_t bucket = static_cast<uint32_t>((r >> 16) % 21u);
        exp_b = static_cast<uint16_t>(bucket < 10u ? (108u + bucket) : (115u + bucket));
    } else {
        // Concentrated normal band (118..124, fits inside base+0..6)
        exp_b = static_cast<uint16_t>(118u + ((r >> 8) % 7u));
    }
    return static_cast<uint16_t>((sign << 15) | (exp_b << 7) | mant);
}

// -----------------------------------------------------------------------------
// Minimal JSON Builder
// -----------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    out += "\"";
    return out;
}

std::string json_num(double v, int prec = 4) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

struct JsonKV {
    std::string key;
    std::string raw;
};

std::string json_obj(const std::vector<JsonKV>& kvs, int indent = 2) {
    if (kvs.empty()) return "{}";
    std::string pad(indent, ' ');
    std::string close_pad(std::max(0, indent - 2), ' ');
    std::string s = "{\n";
    for (size_t i = 0; i < kvs.size(); ++i) {
        s += pad + json_escape(kvs[i].key) + ": " + kvs[i].raw;
        if (i + 1 < kvs.size()) s += ",";
        s += "\n";
    }
    s += close_pad + "}";
    return s;
}

std::string json_arr(const std::vector<std::string>& items, int indent = 4) {
    if (items.empty()) return "[]";
    std::string pad(indent, ' ');
    std::string close_pad(std::max(0, indent - 2), ' ');
    std::string s = "[\n";
    for (size_t i = 0; i < items.size(); ++i) {
        s += pad + items[i];
        if (i + 1 < items.size()) s += ",";
        s += "\n";
    }
    s += close_pad + "]";
    return s;
}

// -----------------------------------------------------------------------------
// System & VM Inspection Helpers
// -----------------------------------------------------------------------------

std::string sysctl_str(const char* name) {
    size_t sz = 0;
    if (sysctlbyname(name, nullptr, &sz, nullptr, 0) != 0 || sz == 0) return "";
    std::string buf(sz, '\0');
    if (sysctlbyname(name, &buf[0], &sz, nullptr, 0) != 0) return "";
    while (!buf.empty() && buf.back() == '\0') buf.pop_back();
    return buf;
}

uint64_t sysctl_u64(const char* name) {
    uint64_t v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname(name, &v, &sz, nullptr, 0) == 0) return v;
    uint32_t v32 = 0;
    sz = sizeof(v32);
    if (sysctlbyname(name, &v32, &sz, nullptr, 0) == 0) return v32;
    return 0;
}

struct VmSnapshot {
    uint64_t page_size = 16384;
    uint64_t external_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t active_bytes = 0;
    uint64_t inactive_bytes = 0;
    uint64_t wired_bytes = 0;
    uint64_t speculative_bytes = 0;
    uint64_t phys_footprint_bytes = 0;
    uint64_t reclaimable_bytes = 0;
};

VmSnapshot sample_vm() {
    VmSnapshot s;
    vm_size_t ps = 0;
    host_page_size(mach_host_self(), &ps);
    s.page_size = ps ? ps : 16384;

    vm_statistics64_data_t vmstat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vmstat), &count) == KERN_SUCCESS) {
        s.external_bytes = static_cast<uint64_t>(vmstat.external_page_count) * s.page_size;
        s.free_bytes = static_cast<uint64_t>(vmstat.free_count) * s.page_size;
        s.active_bytes = static_cast<uint64_t>(vmstat.active_count) * s.page_size;
        s.inactive_bytes = static_cast<uint64_t>(vmstat.inactive_count) * s.page_size;
        s.wired_bytes = static_cast<uint64_t>(vmstat.wire_count) * s.page_size;
        s.speculative_bytes = static_cast<uint64_t>(vmstat.speculative_count) * s.page_size;
    }

    task_vm_info_data_t tvm{};
    mach_msg_type_number_t tcount = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&tvm), &tcount) == KERN_SUCCESS) {
        s.phys_footprint_bytes = tvm.phys_footprint;
    }
    s.reclaimable_bytes = s.free_bytes + s.inactive_bytes + s.speculative_bytes;
    return s;
}

struct IoSlotState {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> free_slots;
    std::atomic<int> io_errs{0};
    std::atomic<uint64_t> bytes_read{0};
    explicit IoSlotState(int qd) : free_slots(qd) {
        for (int s = 0; s < qd; ++s) free_slots[s] = s;
    }
};

// -----------------------------------------------------------------------------
// Metal Context & Temp File RAII
// -----------------------------------------------------------------------------

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> psoNop = nil;
    id<MTLComputePipelineState> psoReadBw = nil;
    id<MTLComputePipelineState> psoCopyBw = nil;
    id<MTLComputePipelineState> psoGemvBf16 = nil;
    id<MTLComputePipelineState> psoGemvF11 = nil;
    id<MTLComputePipelineState> psoF11Decode = nil;
    bool msl4_supported = false;
    bool mtlio_supported = false;
};

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "FATAL: Metal function '%s' not found in library\n", [name UTF8String]);
        exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "FATAL: Pipeline error for '%s': %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        exit(1);
    }
    return pso;
}

MetalCtx init_metal(const std::string& kernels_path) {
    MetalCtx ctx;
    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) {
        fprintf(stderr, "FATAL: MTLCreateSystemDefaultDevice() returned nil\n");
        exit(1);
    }
    ctx.queue = [ctx.device newCommandQueue];

    std::ifstream ifs(kernels_path);
    if (!ifs) {
        fprintf(stderr, "FATAL: Unable to open Metal kernels file: %s\n", kernels_path.c_str());
        exit(1);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];

    MTLCompileOptions* opts32 = [MTLCompileOptions new];
    opts32.languageVersion = MTLLanguageVersion3_2;
    NSError* err = nil;
    ctx.library = [ctx.device newLibraryWithSource:src options:opts32 error:&err];
    if (!ctx.library) {
        fprintf(stderr, "FATAL: MSL 3.2 runtime compile failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        exit(1);
    }

    ctx.psoNop = make_pso(ctx.device, ctx.library, @"nop_kernel");
    ctx.psoReadBw = make_pso(ctx.device, ctx.library, @"mem_read_bw");
    ctx.psoCopyBw = make_pso(ctx.device, ctx.library, @"mem_copy_bw");
    ctx.psoGemvBf16 = make_pso(ctx.device, ctx.library, @"gemv_bf16_k");
    ctx.psoGemvF11 = make_pso(ctx.device, ctx.library, @"gemv_f11_k");
    ctx.psoF11Decode = make_pso(ctx.device, ctx.library, @"f11_decode_k");

    // Probe MSL 4.0 support
    MTLCompileOptions* opts40 = [MTLCompileOptions new];
    opts40.languageVersion = MTLLanguageVersion4_0;
    NSError* err40 = nil;
    id<MTLLibrary> lib40 = [ctx.device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\nkernel void t(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] += 1.0f; }\n"
        options:opts40 error:&err40];
    ctx.msl4_supported = (lib40 != nil);

    // Probe MTLIOCommandQueue support
    MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
    ioDesc.type = MTLIOCommandQueueTypeConcurrent;
    ioDesc.priority = MTLIOPriorityHigh;
    ioDesc.maxCommandBufferCount = 64;
    ioDesc.maxCommandsInFlight = 64;
    NSError* ioErr = nil;
    id<MTLIOCommandQueue> ioq = [ctx.device newIOCommandQueueWithDescriptor:ioDesc error:&ioErr];
    ctx.mtlio_supported = (ioq != nil);

    return ctx;
}

struct TempFileGuard {
    std::string path;
    bool keep = false;
    ~TempFileGuard() {
        if (!keep && !path.empty()) {
            unlink(path.c_str());
        }
    }
};

// Mirror kernel parameter structs
struct MemBwParams {
    uint32_t n_vec4;
};

struct GemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t batch_stride_elems;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct F11GemvParams {
    uint32_t rows;
    uint32_t k;
    uint32_t expert_bytes;
    uint32_t y_stride;
    uint32_t x_stride;
    uint32_t base_idx;
};

struct F11DecParams {
    uint32_t rows;
    uint32_t k;
};

// -----------------------------------------------------------------------------
// Suite Results Structs (for Model Roofline & JSON)
// -----------------------------------------------------------------------------

struct BenchSummary {
    // Device
    std::string cpu_brand;
    std::string gpu_name;
    uint64_t ncpu = 0;
    uint64_t super_cores = 0;
    uint64_t perf_cores = 0;
    uint64_t ram_bytes = 0;
    uint64_t page_size = 0;
    uint64_t avail_mem_bytes = 0;
    uint64_t rec_max_ws = 0;
    uint64_t max_buf_len = 0;
    uint64_t max_tg_mem = 0;
    uint64_t apfs_free_bytes = 0;
    uint64_t apfs_bsize = 0;

    // Memory
    double gpu_read_shared_gbps = 0;
    double gpu_read_private_gbps = 0;
    double gpu_copy_shared_gbps = 0;
    double gpu_copy_private_gbps = 0;
    double cpu_read_peak_gbps = 0;
    double cpu_copy_peak_gbps = 0;

    // GEMV
    double lm_head_bf16_gbps = 0;
    double lm_head_f11_dram_gbps = 0;
    double lm_head_f11_equiv_gbps = 0;
    double gate_up_bf16_gbps = 0;
    double gate_up_f11_dram_gbps = 0;
    double gate_up_f11_equiv_gbps = 0;
    double gate_up_f11_hi_equiv_gbps = 0;
    double down_bf16_gbps = 0;
    double down_f11_dram_gbps = 0;
    double down_f11_equiv_gbps = 0;
    double dense_bf16_gbps = 0;
    double dense_f11_equiv_gbps = 0;
    double avg_f11_expert_bytes = 4440000.0;  // measured dense+RecK+esc

    // SSD
    double ssd_write_gbps = 0;
    double ssd_seq_peak_gbps = 0;
    double calib_d_gbps = 0;
    double calib_t0_ms = 0;
    double pread_417_best_gbps = 0;
    int pread_417_best_qd = 16;
    double mtlio_417_best_gbps = 0;
    int mtlio_417_best_qd = 16;
    double pread_ngram_p50_ms = 0;
    double pread_ngram_p95_ms = 0;
    double mtlio_ngram_p50_ms = 0;
    double mtlio_ngram_p95_ms = 0;
    bool mtlio_populates_ubc = false;

    // Contention
    double solo_gpu_bf16_gbps = 0;
    double solo_gpu_f11_equiv_gbps = 0;
    double solo_ssd_pread_gbps = 0;
    double solo_ssd_mtlio_gbps = 0;
    double ov_pread_gpu_pct = 0;
    double ov_pread_ssd_pct = 0;
    double ov_pread_ssd_gbps = 0;
    double solo_pread_dext_mb = 0;
    double ov_mtlio_gpu_pct = 0;
    double ov_mtlio_ssd_pct = 0;
    double ov_mtlio_ssd_gbps = 0;
    double ov_cpu_gpu_pct = 0;
    double ov_bf16_gpu_pct = 0;
    double ov_bf16_ssd_gbps = 0;

    // Overhead
    double wake_us_p50 = 0;
    double sync_nop_us_p50 = 0;
    double pipe_nop_us = 0;
    double shared_event_us_p50 = 0;
};

// -----------------------------------------------------------------------------
// Suite 1: Device & Environment Capabilities
// -----------------------------------------------------------------------------

std::string run_suite_device(const MetalCtx& ctx, const std::string& io_dir, BenchSummary& sum) {
    printf("=== Suite 1: Device & Environment Capabilities ===\n");
    sum.cpu_brand = sysctl_str("machdep.cpu.brand_string");
    sum.ncpu = sysctl_u64("hw.ncpu");
    sum.super_cores = sysctl_u64("hw.perflevel0.physicalcpu");
    sum.perf_cores = sysctl_u64("hw.perflevel1.physicalcpu");
    std::string p0_name = sysctl_str("hw.perflevel0.name");
    std::string p1_name = sysctl_str("hw.perflevel1.name");
    sum.ram_bytes = sysctl_u64("hw.memsize");

    VmSnapshot vm = sample_vm();
    sum.page_size = vm.page_size;
    sum.avail_mem_bytes = vm.reclaimable_bytes;

    sum.gpu_name = [[ctx.device name] UTF8String];
    const bool unified = [ctx.device hasUnifiedMemory];
    sum.rec_max_ws = [ctx.device recommendedMaxWorkingSetSize];
    sum.max_buf_len = [ctx.device maxBufferLength];
    sum.max_tg_mem = [ctx.device maxThreadgroupMemoryLength];
    const bool apple9 = [ctx.device supportsFamily:MTLGPUFamilyApple9];
    const bool apple10 = [ctx.device supportsFamily:MTLGPUFamilyApple10];
    const bool metal3 = [ctx.device supportsFamily:MTLGPUFamilyMetal3];
    const bool metal4 = [ctx.device supportsFamily:MTLGPUFamilyMetal4];

    struct statfs sfs{};
    std::string fs_type = "unknown";
    if (statfs(io_dir.c_str(), &sfs) == 0) {
        sum.apfs_bsize = sfs.f_bsize;
        sum.apfs_free_bytes = static_cast<uint64_t>(sfs.f_bavail) * sfs.f_bsize;
        fs_type = sfs.f_fstypename;
    }

    printf("CPU         : %s (%llu logical: %llu %s + %llu %s)\n",
           sum.cpu_brand.c_str(), sum.ncpu, sum.super_cores, p0_name.c_str(), sum.perf_cores, p1_name.c_str());
    printf("Memory      : %.2f GiB physical | vm_reclaimable: %.2f GiB | page: %llu B\n",
           sum.ram_bytes / double(1ULL << 30), sum.avail_mem_bytes / double(1ULL << 30), sum.page_size);
    printf("VM snapshot : active %.2f GiB, inactive %.2f GiB, wired %.2f GiB, external(UBC) %.2f GiB, free %.2f GiB\n",
           vm.active_bytes / double(1ULL << 30), vm.inactive_bytes / double(1ULL << 30),
           vm.wired_bytes / double(1ULL << 30), vm.external_bytes / double(1ULL << 30),
           vm.free_bytes / double(1ULL << 30));
    printf("GPU         : %s | unified=%d | recMaxWorkingSet=%.2f GiB | maxBuffer=%.2f GiB | maxTGMem=%llu B\n",
           sum.gpu_name.c_str(), unified ? 1 : 0,
           sum.rec_max_ws / double(1ULL << 30), sum.max_buf_len / double(1ULL << 30), sum.max_tg_mem);
    printf("Metal caps  : Apple9=%d Apple10=%d Metal3=%d Metal4=%d | MSL3.2=1 MSL4.0=%d | MTLIO=%d\n",
           apple9 ? 1 : 0, apple10 ? 1 : 0, metal3 ? 1 : 0, metal4 ? 1 : 0,
           ctx.msl4_supported ? 1 : 0, ctx.mtlio_supported ? 1 : 0);
    printf("Filesystem  : %s | block=%llu B | free=%.2f GiB\n\n",
           fs_type.c_str(), sum.apfs_bsize, sum.apfs_free_bytes / double(1ULL << 30));

    return json_obj({
        {"cpu_brand", json_escape(sum.cpu_brand)},
        {"logical_cpus", std::to_string(sum.ncpu)},
        {"perf_level0_cores", std::to_string(sum.super_cores)},
        {"perf_level0_name", json_escape(p0_name)},
        {"perf_level1_cores", std::to_string(sum.perf_cores)},
        {"perf_level1_name", json_escape(p1_name)},
        {"ram_bytes", std::to_string(sum.ram_bytes)},
        {"page_size_bytes", std::to_string(sum.page_size)},
        {"vm_reclaimable_bytes", std::to_string(sum.avail_mem_bytes)},
        {"vm_external_bytes", std::to_string(vm.external_bytes)},
        {"gpu_name", json_escape(sum.gpu_name)},
        {"has_unified_memory", unified ? "true" : "false"},
        {"recommended_max_working_set_bytes", std::to_string(sum.rec_max_ws)},
        {"max_buffer_length_bytes", std::to_string(sum.max_buf_len)},
        {"max_threadgroup_memory_bytes", std::to_string(sum.max_tg_mem)},
        {"family_apple9", apple9 ? "true" : "false"},
        {"family_apple10", apple10 ? "true" : "false"},
        {"family_metal3", metal3 ? "true" : "false"},
        {"family_metal4", metal4 ? "true" : "false"},
        {"msl_4_0_runtime_ok", ctx.msl4_supported ? "true" : "false"},
        {"mtlio_supported", ctx.mtlio_supported ? "true" : "false"},
        {"fs_type", json_escape(fs_type)},
        {"fs_block_size", std::to_string(sum.apfs_bsize)},
        {"fs_free_bytes", std::to_string(sum.apfs_free_bytes)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 2: Unified Memory Bandwidth (GPU & CPU)
// -----------------------------------------------------------------------------

std::string run_suite_memory(const MetalCtx& ctx, BenchSummary& sum) {
    printf("=== Suite 2: Unified Memory Bandwidth (512 MiB Working Set, Cold DRAM) ===\n");
    const size_t kBytes = 512ULL << 20;
    const size_t kHalfBytes = 256ULL << 20;
    const uint32_t kTgs = 1024;
    const uint32_t kTgThreads = 256;
    const int kWarmup = 3;
    const int kIters = 20;

    id<MTLBuffer> sharedSrc = [ctx.device newBufferWithLength:kBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sharedDst = [ctx.device newBufferWithLength:kHalfBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> sinkBuf = [ctx.device newBufferWithLength:kTgs * 16 options:MTLResourceStorageModeShared];

    // Fill sharedSrc with non-zero PRNG data
    {
        uint64_t* p = static_cast<uint64_t*>([sharedSrc contents]);
        SplitMix64 rng(0x12345678ULL);
        for (size_t i = 0; i < kBytes / 8; ++i) p[i] = rng.next();
        memset([sharedDst contents], 0x5a, kHalfBytes);
    }

    id<MTLBuffer> privSrc = [ctx.device newBufferWithLength:kBytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> privDst = [ctx.device newBufferWithLength:kHalfBytes options:MTLResourceStorageModePrivate];
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:sharedSrc sourceOffset:0 toBuffer:privSrc destinationOffset:0 size:kBytes];
        [blit copyFromBuffer:sharedDst sourceOffset:0 toBuffer:privDst destinationOffset:0 size:kHalfBytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    auto bench_read = [&](id<MTLBuffer> buf, const char* label) -> std::pair<double, double> {
        MemBwParams p{static_cast<uint32_t>(kBytes / 16)};
        std::vector<double> gpu_times;
        for (int it = 0; it < kWarmup + kIters; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoReadBw];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setBuffer:sinkBuf offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(kTgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= kWarmup) {
                    const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                    if (dt > 0) gpu_times.push_back(dt);
                }
            }
        }
        // Also batched 20-dispatch wall+GPU CB
        double batch_gpu_dt = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.psoReadBw];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBuffer:sinkBuf offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            for (int it = 0; it < kIters; ++it) {
                [enc dispatchThreadgroups:MTLSizeMake(kTgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            batch_gpu_dt = [cb GPUEndTime] - [cb GPUStartTime];
        }
        Stats st = compute_stats(gpu_times);
        const double single_gbps = (kBytes / 1e9) / st.p50;
        const double batch_gbps = ((kBytes * double(kIters)) / 1e9) / batch_gpu_dt;
        printf("GPU Read  %-8s : p50 %.2f GB/s (%.2f ms) | batched %.2f GB/s\n",
               label, single_gbps, st.p50 * 1e3, batch_gbps);
        return {single_gbps, batch_gbps};
    };

    auto bench_copy = [&](id<MTLBuffer> src, id<MTLBuffer> dst, const char* label) -> std::pair<double, double> {
        MemBwParams p{static_cast<uint32_t>(kHalfBytes / 16)};
        const double moved = double(kHalfBytes) * 2.0;  // 256 MiB read + 256 MiB write = 512 MiB
        std::vector<double> gpu_times;
        for (int it = 0; it < kWarmup + kIters; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoCopyBw];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(kTgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= kWarmup) {
                    const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                    if (dt > 0) gpu_times.push_back(dt);
                }
            }
        }
        double batch_gpu_dt = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.psoCopyBw];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            for (int it = 0; it < kIters; ++it) {
                [enc dispatchThreadgroups:MTLSizeMake(kTgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(kTgThreads, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            batch_gpu_dt = [cb GPUEndTime] - [cb GPUStartTime];
        }
        Stats st = compute_stats(gpu_times);
        const double single_gbps = (moved / 1e9) / st.p50;
        const double batch_gbps = ((moved * double(kIters)) / 1e9) / batch_gpu_dt;
        printf("GPU Copy  %-8s : p50 %.2f GB/s (%.2f ms) | batched %.2f GB/s\n",
               label, single_gbps, st.p50 * 1e3, batch_gbps);
        return {single_gbps, batch_gbps};
    };

    auto r_sh = bench_read(sharedSrc, "Shared");
    auto r_pr = bench_read(privSrc, "Private");
    auto c_sh = bench_copy(sharedSrc, sharedDst, "Shared");
    auto c_pr = bench_copy(privSrc, privDst, "Private");
    sum.gpu_read_shared_gbps = r_sh.first;
    sum.gpu_read_private_gbps = r_pr.first;
    sum.gpu_copy_shared_gbps = c_sh.first;
    sum.gpu_copy_private_gbps = c_pr.first;

    // Release GPU buffers before CPU test
    sharedSrc = nil; sharedDst = nil; sinkBuf = nil; privSrc = nil; privDst = nil;

    // CPU memory bandwidth (512 MiB read & 2x256 MiB memcpy) using a persistent threadpool per nt
    uint8_t* cpu_src = static_cast<uint8_t*>(aligned_alloc(16384, kBytes));
    uint8_t* cpu_dst = static_cast<uint8_t*>(aligned_alloc(16384, kHalfBytes));
    for (size_t i = 0; i < kBytes; i += 4096) cpu_src[i] = static_cast<uint8_t>(i);
    for (size_t i = 0; i < kHalfBytes; i += 4096) cpu_dst[i] = static_cast<uint8_t>(i);

    std::vector<int> tcounts = {1, 2, 4, 8, 12, static_cast<int>(sum.ncpu > 0 ? sum.ncpu : 15)};
    std::sort(tcounts.begin(), tcounts.end());
    tcounts.erase(std::unique(tcounts.begin(), tcounts.end()), tcounts.end());

    std::vector<std::string> cpu_json;
    volatile uint64_t global_sink = 0;
    for (int nt : tcounts) {
        enum class CpuJob { kRead = 0, kCopy = 1 };
        std::mutex pool_mu;
        std::condition_variable cv_go, cv_done;
        int job_gen = 0;
        int done_count = 0;
        bool stop_pool = false;
        CpuJob cur_job = CpuJob::kRead;
        std::vector<uint64_t> partial_sums(nt, 0);

        const size_t read_chunk_u64 = (kBytes / 8) / nt;
        const size_t copy_chunk = (kHalfBytes / nt) & ~63ULL;
        const uint64_t* base_u64 = reinterpret_cast<const uint64_t*>(cpu_src);

        std::vector<std::thread> th;
        th.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            th.emplace_back([&, t]() {
                int last_gen = 0;
                for (;;) {
                    CpuJob job;
                    {
                        std::unique_lock<std::mutex> lk(pool_mu);
                        cv_go.wait(lk, [&]() { return stop_pool || job_gen != last_gen; });
                        if (stop_pool) break;
                        last_gen = job_gen;
                        job = cur_job;
                    }
                    if (job == CpuJob::kRead) {
                        const size_t lo = t * read_chunk_u64;
                        const size_t hi = (t + 1 == nt) ? (kBytes / 8) : (lo + read_chunk_u64);
                        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        size_t i = lo;
                        for (; i + 4 <= hi; i += 4) {
                            a0 += base_u64[i];
                            a1 += base_u64[i + 1];
                            a2 += base_u64[i + 2];
                            a3 += base_u64[i + 3];
                        }
                        for (; i < hi; ++i) a0 += base_u64[i];
                        partial_sums[t] = a0 + a1 + a2 + a3;
                    } else {
                        const size_t lo = t * copy_chunk;
                        const size_t len = (t + 1 == nt) ? (kHalfBytes - lo) : copy_chunk;
                        memcpy(cpu_dst + lo, cpu_src + lo, len);
                    }
                    {
                        std::lock_guard<std::mutex> lk(pool_mu);
                        if (++done_count == nt) cv_done.notify_one();
                    }
                }
            });
        }

        auto run_pool_job = [&](CpuJob job) {
            {
                std::lock_guard<std::mutex> lk(pool_mu);
                cur_job = job;
                done_count = 0;
                ++job_gen;
            }
            cv_go.notify_all();
            {
                std::unique_lock<std::mutex> lk(pool_mu);
                cv_done.wait(lk, [&]() { return done_count == nt; });
            }
            if (job == CpuJob::kRead) {
                uint64_t tot = 0;
                for (uint64_t v : partial_sums) tot += v;
                global_sink ^= tot;
            }
        };

        run_pool_job(CpuJob::kRead);  // warmup
        std::vector<double> r_times;
        for (int it = 0; it < 5; ++it) {
            auto t0 = Clock::now();
            run_pool_job(CpuJob::kRead);
            r_times.push_back(sec_since(t0));
        }
        run_pool_job(CpuJob::kCopy);  // warmup
        std::vector<double> c_times;
        for (int it = 0; it < 5; ++it) {
            auto t0 = Clock::now();
            run_pool_job(CpuJob::kCopy);
            c_times.push_back(sec_since(t0));
        }

        {
            std::lock_guard<std::mutex> lk(pool_mu);
            stop_pool = true;
        }
        cv_go.notify_all();
        for (auto& x : th) x.join();

        const double r_gbps = (kBytes / 1e9) / compute_stats(r_times).p50;
        const double c_gbps = ((2.0 * kHalfBytes) / 1e9) / compute_stats(c_times).p50;
        sum.cpu_read_peak_gbps = std::max(sum.cpu_read_peak_gbps, r_gbps);
        sum.cpu_copy_peak_gbps = std::max(sum.cpu_copy_peak_gbps, c_gbps);
        printf("CPU %2dT   : read %.2f GB/s | memcpy %.2f GB/s\n", nt, r_gbps, c_gbps);
        cpu_json.push_back(json_obj({
            {"threads", std::to_string(nt)},
            {"read_gbps", json_num(r_gbps, 2)},
            {"copy_gbps", json_num(c_gbps, 2)},
        }, 8));
    }
    (void)global_sink;
    free(cpu_src);
    free(cpu_dst);
    printf("\n");

    return json_obj({
        {"gpu_read_shared_p50_gbps", json_num(r_sh.first, 2)},
        {"gpu_read_shared_batched_gbps", json_num(r_sh.second, 2)},
        {"gpu_read_private_p50_gbps", json_num(r_pr.first, 2)},
        {"gpu_read_private_batched_gbps", json_num(r_pr.second, 2)},
        {"gpu_copy_shared_p50_gbps", json_num(c_sh.first, 2)},
        {"gpu_copy_shared_batched_gbps", json_num(c_sh.second, 2)},
        {"gpu_copy_private_p50_gbps", json_num(c_pr.first, 2)},
        {"gpu_copy_private_batched_gbps", json_num(c_pr.second, 2)},
        {"cpu_scaling", json_arr(cpu_json, 6)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 3: F11 Bitwise Correctness Gate & Cold-DRAM Qwen4 GEMV Benchmarks
// -----------------------------------------------------------------------------

struct EncodedPool {
    int n_mats = 0;
    int rows = 0;
    int k = 0;
    uint64_t expert_bytes = 0;
    id<MTLBuffer> bf16Buf = nil;
    id<MTLBuffer> f11Buf = nil;
    id<MTLBuffer> escBuf = nil;
    uint64_t f11_total_bytes = 0;
    uint64_t bf16_total_bytes = 0;
    double avg_exc_rate = 0.0;
};

EncodedPool build_pool(id<MTLDevice> dev, int n_mats, int rows, int k, double outlier_prob, uint64_t seed, bool alloc_bf16) {
    EncodedPool pool;
    pool.n_mats = n_mats;
    pool.rows = rows;
    pool.k = k;
    pool.expert_bytes = f11::expert_block_bytes(rows, k);
    const uint64_t mat_elems = static_cast<uint64_t>(rows) * k;
    const uint64_t bf16_mat_bytes = mat_elems * sizeof(uint16_t);
    pool.bf16_total_bytes = static_cast<uint64_t>(n_mats) * bf16_mat_bytes;

    if (alloc_bf16) {
        pool.bf16Buf = [dev newBufferWithLength:pool.bf16_total_bytes options:MTLResourceStorageModeShared];
        if (!pool.bf16Buf) {
            fprintf(stderr, "FATAL: Failed to allocate BF16 pool (%llu bytes)\n", pool.bf16_total_bytes);
            exit(1);
        }
    }
    const uint64_t f11_blocks_bytes = static_cast<uint64_t>(n_mats) * pool.expert_bytes;
    pool.f11Buf = [dev newBufferWithLength:f11_blocks_bytes options:MTLResourceStorageModeShared];
    if (!pool.f11Buf) {
        fprintf(stderr, "FATAL: Failed to allocate F11 pool (%llu bytes)\n", f11_blocks_bytes);
        exit(1);
    }

    uint16_t* bf16_ptr = alloc_bf16 ? static_cast<uint16_t*>([pool.bf16Buf contents]) : nullptr;
    uint8_t* f11_ptr = static_cast<uint8_t*>([pool.f11Buf contents]);

    std::vector<std::vector<uint8_t>> per_esc(n_mats);
    std::atomic<int> next_idx{0};
    const int nthreads = std::min(n_mats, 12);
    std::atomic<bool> ok{true};

    std::vector<std::thread> workers;
    for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&]() {
            std::vector<uint16_t> local_w;
            if (!alloc_bf16) local_w.resize(mat_elems);
            for (;;) {
                const int m = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (m >= n_mats) break;
                SplitMix64 rng(seed + static_cast<uint64_t>(m) * 0x9e3779b97f4a7c15ULL);
                uint16_t* w = alloc_bf16 ? (bf16_ptr + static_cast<uint64_t>(m) * mat_elems) : local_w.data();
                for (uint64_t i = 0; i < mat_elems; ++i) {
                    w[i] = gen_weight_bf16(rng, outlier_prob);
                }
                uint8_t* blk = f11_ptr + static_cast<uint64_t>(m) * pool.expert_bytes;
                if (!f11::encode_k(w, rows, k, blk, per_esc[m], 0)) {
                    ok.store(false);
                    break;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (!ok.load()) {
        fprintf(stderr, "FATAL: f11::encode_k failed (shape or >255 exceptions per thread)\n");
        exit(1);
    }

    // Rebase and concatenate exception lists
    uint64_t total_esc = 0;
    for (int m = 0; m < n_mats; ++m) total_esc += per_esc[m].size();
    // +64 zero slack bytes so vectorized/unaligned reads near end of esc never OOB
    pool.escBuf = [dev newBufferWithLength:std::max<uint64_t>(64, total_esc + 64) options:MTLResourceStorageModeShared];
    uint8_t* esc_dst = static_cast<uint8_t*>([pool.escBuf contents]);
    memset(esc_dst, 0, std::max<uint64_t>(64, total_esc + 64));

    uint64_t off = 0;
    for (int m = 0; m < n_mats; ++m) {
        if (off > 0 && !f11::rebase_k(f11_ptr + static_cast<uint64_t>(m) * pool.expert_bytes, rows, k, off)) {
            fprintf(stderr, "FATAL: f11::rebase_k overflow\n");
            exit(1);
        }
        if (!per_esc[m].empty()) {
            memcpy(esc_dst + off, per_esc[m].data(), per_esc[m].size());
            off += per_esc[m].size();
        }
    }
    pool.f11_total_bytes = f11_blocks_bytes + total_esc;
    pool.avg_exc_rate = static_cast<double>(total_esc) / static_cast<double>(static_cast<uint64_t>(n_mats) * mat_elems);
    return pool;
}

void run_correctness_gate(const MetalCtx& ctx) {
    printf("=== Suite 3A: Lossless F11 Metal Correctness Gate ===\n");

    // 1. All 65,536 BF16 bit patterns in [256, 512]
    {
        const int rows = 256, k = 512;
        const size_t n = static_cast<size_t>(rows) * k;
        std::vector<uint16_t> orig(n);
        for (size_t i = 0; i < n; ++i) orig[i] = static_cast<uint16_t>(i & 0xffffu);

        const uint64_t ebytes = f11::expert_block_bytes(rows, k);
        std::vector<uint8_t> blk(ebytes, 0), esc;
        if (!f11::encode_k(orig.data(), rows, k, blk.data(), esc, 0)) {
            fprintf(stderr, "FATAL: encode_k failed on 65536 bit pattern test\n");
            exit(1);
        }

        id<MTLBuffer> wBuf = [ctx.device newBufferWithBytes:blk.data() length:blk.size() options:MTLResourceStorageModeShared];
        std::vector<uint8_t> esc_pad = esc;
        esc_pad.resize(esc.size() + 64, 0);
        id<MTLBuffer> escBuf = [ctx.device newBufferWithBytes:esc_pad.data() length:esc_pad.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [ctx.device newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];

        F11DecParams dp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k)};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.psoF11Decode];
            [enc setBuffer:wBuf offset:0 atIndex:0];
            [enc setBuffer:escBuf offset:0 atIndex:1];
            [enc setBuffer:outBuf offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rows * 8 + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const uint16_t* got = static_cast<const uint16_t*>([outBuf contents]);
        size_t mismatches = 0;
        for (size_t i = 0; i < n; ++i) {
            if (got[i] != orig[i]) ++mismatches;
        }
        if (mismatches != 0) {
            fprintf(stderr, "FATAL: All-65536 BF16 Metal decode FAILED (%zu mismatches)\n", mismatches);
            exit(1);
        }
        printf("PASS [65536 BF16 bit patterns 256x512] : 0 / %zu bit mismatches\n", n);
    }

    // 2. Qwen4 shapes: [1024, 2048] (1.5% exc), [1024, 2048] (16% exc -> tests global fallback), [2048, 512] (1.5% exc)
    struct TestShape {
        const char* name;
        int rows;
        int k;
        double exc_prob;
        bool require_fallback;
    };
    const TestShape shapes[] = {
        {"gate_up [1024,2048] ~1.5% exc", 1024, 2048, 0.015, false},
        {"gate_up [1024,2048] ~16%  exc", 1024, 2048, 0.160, true},
        {"down    [2048, 512] ~1.5% exc", 2048, 512, 0.015, false},
    };
    for (const auto& ts : shapes) {
        const size_t n = static_cast<size_t>(ts.rows) * ts.k;
        SplitMix64 rng(0xabcdef01ULL + ts.rows + static_cast<uint64_t>(ts.exc_prob * 1000));
        std::vector<uint16_t> orig(n);
        for (size_t i = 0; i < n; ++i) orig[i] = gen_weight_bf16(rng, ts.exc_prob);

        std::vector<float> x_vec(ts.k);
        for (int c = 0; c < ts.k; ++c) x_vec[c] = static_cast<float>(rng.uniform01() * 2.0 - 1.0);

        const uint64_t ebytes = f11::expert_block_bytes(ts.rows, ts.k);
        std::vector<uint8_t> blk(ebytes, 0), esc;
        if (!f11::encode_k(orig.data(), ts.rows, ts.k, blk.data(), esc, 0)) {
            fprintf(stderr, "FATAL: encode_k failed on %s\n", ts.name);
            exit(1);
        }
        std::vector<uint16_t> cpu_dec(n, 0);
        if (!f11::decode_k(blk.data(), ts.rows, ts.k, esc.data(), 0, esc.size(), cpu_dec.data()) || cpu_dec != orig) {
            fprintf(stderr, "FATAL: CPU f11::decode_k mismatch on %s\n", ts.name);
            exit(1);
        }

        // Count SIMD-groups (4 rows/SIMD-group) exceeding kF11ExcW=256 uint32 words in shared memory
        const uint64_t dense_k = f11::dense_bytes_k(ts.rows, ts.k);
        const int total_groups = ts.rows / 4;
        int fallback_groups = 0;
        for (int g = 0; g < total_groups; ++g) {
            f11::RecK r0{}, r3{};
            memcpy(&r0, blk.data() + dense_k + static_cast<size_t>(g * 4) * f11::kRecK, sizeof(f11::RecK));
            memcpy(&r3, blk.data() + dense_k + static_cast<size_t>(g * 4 + 3) * f11::kRecK, sizeof(f11::RecK));
            const uint32_t s0a = r0.start & ~3u;
            const uint32_t s1 = r3.start + r3.n;
            const uint32_t words = ((s1 - s0a) >> 2) + 2u;
            if (words > 256u) ++fallback_groups;
        }
        if (ts.require_fallback && fallback_groups == 0) {
            fprintf(stderr, "FATAL: fallback gate test %s triggered 0/%d global fallback groups\n",
                    ts.name, total_groups);
            exit(1);
        }
        const double exc_pct = 100.0 * static_cast<double>(esc.size()) / static_cast<double>(n);

        std::vector<uint8_t> esc_pad = esc;
        esc_pad.resize(esc.size() + 64, 0);

        id<MTLBuffer> bf16Buf = [ctx.device newBufferWithBytes:orig.data() length:n * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> f11Buf = [ctx.device newBufferWithBytes:blk.data() length:blk.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> escBuf = [ctx.device newBufferWithBytes:esc_pad.data() length:esc_pad.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> decBuf = [ctx.device newBufferWithLength:n * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf = [ctx.device newBufferWithBytes:x_vec.data() length:ts.k * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yBf16Buf = [ctx.device newBufferWithLength:ts.rows * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yF11Buf = [ctx.device newBufferWithLength:ts.rows * 4 options:MTLResourceStorageModeShared];

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            F11DecParams dp{static_cast<uint32_t>(ts.rows), static_cast<uint32_t>(ts.k)};
            [enc setComputePipelineState:ctx.psoF11Decode];
            [enc setBuffer:f11Buf offset:0 atIndex:0];
            [enc setBuffer:escBuf offset:0 atIndex:1];
            [enc setBuffer:decBuf offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ts.rows * 8 + 127) / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            GemvParams gp{static_cast<uint32_t>(ts.rows), static_cast<uint32_t>(ts.k),
                          static_cast<uint32_t>(n), static_cast<uint32_t>(ts.rows), static_cast<uint32_t>(ts.k), 0};
            [enc setComputePipelineState:ctx.psoGemvBf16];
            [enc setBuffer:bf16Buf offset:0 atIndex:0];
            [enc setBuffer:xBuf offset:0 atIndex:1];
            [enc setBuffer:yBf16Buf offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ts.rows + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            F11GemvParams fp{static_cast<uint32_t>(ts.rows), static_cast<uint32_t>(ts.k),
                             static_cast<uint32_t>(ebytes), static_cast<uint32_t>(ts.rows), static_cast<uint32_t>(ts.k), 0};
            [enc setComputePipelineState:ctx.psoGemvF11];
            [enc setBuffer:f11Buf offset:0 atIndex:0];
            [enc setBuffer:escBuf offset:0 atIndex:1];
            [enc setBuffer:xBuf offset:0 atIndex:2];
            [enc setBuffer:yF11Buf offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((ts.rows + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        const uint16_t* dec_gpu = static_cast<const uint16_t*>([decBuf contents]);
        size_t bit_mismatches = 0;
        for (size_t i = 0; i < n; ++i) {
            if (dec_gpu[i] != orig[i]) ++bit_mismatches;
        }
        const float* y_bf16 = static_cast<const float*>([yBf16Buf contents]);
        const float* y_f11 = static_cast<const float*>([yF11Buf contents]);
        uint32_t max_ulp = 0;
        double max_abs_diff = 0.0;
        double max_rel_cpu = 0.0;
        for (int r = 0; r < ts.rows; ++r) {
            double cpu_ref = 0.0;
            for (int c = 0; c < ts.k; ++c) {
                cpu_ref += static_cast<double>(x_vec[c]) * static_cast<double>(bf16_to_f32(orig[static_cast<size_t>(r) * ts.k + c]));
            }
            const uint32_t u = ulp_diff_f32(y_bf16[r], y_f11[r]);
            max_ulp = std::max(max_ulp, u);
            max_abs_diff = std::max(max_abs_diff, std::abs(static_cast<double>(y_bf16[r]) - static_cast<double>(y_f11[r])));
            const double denom = std::max(1e-3, std::abs(cpu_ref));
            const double rel = std::abs(static_cast<double>(y_f11[r]) - cpu_ref) / denom;
            max_rel_cpu = std::max(max_rel_cpu, rel);
        }
        if (bit_mismatches != 0 || max_ulp > 1 || max_rel_cpu > 1e-3) {
            fprintf(stderr, "FATAL: Gate failed on %s (bit_mis=%zu, max_ulp=%u, max_rel_cpu=%e)\n",
                    ts.name, bit_mismatches, max_ulp, max_rel_cpu);
            exit(1);
        }
        printf("PASS [%s] : exc=%.2f%% (%d/%d fallback) | 0/%zu dec | max_ulp=%u (abs=%g) | vs FP64=%.2e\n",
               ts.name, exc_pct, fallback_groups, total_groups, n, max_ulp, max_abs_diff, max_rel_cpu);
    }
    printf("\n");
}

struct GemvBenchResult {
    std::string label;
    int batch = 1;
    int rows = 0;
    int k = 0;
    double bf16_us = 0;
    double bf16_single_us = 0;
    double bf16_gbps = 0;
    double f11_us = 0;
    double f11_single_us = 0;
    double f11_dram_gbps = 0;
    double f11_equiv_gbps = 0;
    double speedup = 0;
    double f11_exc_pct = 0;
};

GemvBenchResult bench_gemv_case(const MetalCtx& ctx, const char* label, int n_pool, int batch, int rows, int k,
                                double outlier_prob, bool run_bf16, int pipe_n,
                                double ref_bf16_us = 0.0, double ref_bf16_gbps = 0.0,
                                double ref_bf16_single_us = 0.0) {
    EncodedPool pool = build_pool(ctx.device, n_pool, rows, k, outlier_prob, 0x77770000ULL + rows * 13 + k, run_bf16);
    const int n_batches = n_pool / batch;
    id<MTLBuffer> xBuf = [ctx.device newBufferWithLength:static_cast<size_t>(batch) * k * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> yBuf = [ctx.device newBufferWithLength:static_cast<size_t>(pipe_n) * batch * rows * 4 options:MTLResourceStorageModeShared];
    float* xp = static_cast<float*>([xBuf contents]);
    SplitMix64 rng(0x55551111ULL);
    for (size_t i = 0; i < static_cast<size_t>(batch) * k; ++i) xp[i] = static_cast<float>(rng.uniform01() * 2.0 - 1.0);

    const double bf16_bytes_per_launch = static_cast<double>(batch) * rows * k * 2.0;
    const double f11_bytes_per_launch = static_cast<double>(batch) * (static_cast<double>(pool.f11_total_bytes) / n_pool);
    const int warmup_dispatches = std::clamp(static_cast<int>(std::ceil((0.05 * 200e9) / bf16_bytes_per_launch)), pipe_n, 512);

    GemvBenchResult res;
    res.label = label;
    res.batch = batch;
    res.rows = rows;
    res.k = k;
    res.f11_exc_pct = pool.avg_exc_rate * 100.0;
    res.bf16_us = ref_bf16_us;
    res.bf16_gbps = ref_bf16_gbps;
    res.bf16_single_us = ref_bf16_single_us;

    MTLSize grid = MTLSizeMake((rows + 15) / 16, batch, 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);
    const size_t y_bytes = static_cast<size_t>(batch) * rows * 4;

    if (run_bf16) {
        // Sustained GPU clock warmup (>= ~50 ms of GPU work)
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.psoGemvBf16];
            [enc setBuffer:pool.bf16Buf offset:0 atIndex:0];
            [enc setBuffer:xBuf offset:0 atIndex:1];
            for (int w = 0; w < warmup_dispatches; ++w) {
                const uint32_t base_idx = static_cast<uint32_t>((w % n_batches) * batch);
                GemvParams gp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                              static_cast<uint32_t>(rows * k), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                [enc setBuffer:yBuf offset:static_cast<NSUInteger>(w % pipe_n) * y_bytes atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Pipelined steady-state GPU throughput (5 runs x pipe_n dispatches across cold pool)
        std::vector<double> pipe_times;
        for (int it = 0; it < 5; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoGemvBf16];
                [enc setBuffer:pool.bf16Buf offset:0 atIndex:0];
                [enc setBuffer:xBuf offset:0 atIndex:1];
                for (int p = 0; p < pipe_n; ++p) {
                    const uint32_t base_idx = static_cast<uint32_t>(((it * pipe_n + p) % n_batches) * batch);
                    GemvParams gp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                  static_cast<uint32_t>(rows * k), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                    [enc setBuffer:yBuf offset:static_cast<NSUInteger>(p) * y_bytes atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0) pipe_times.push_back(dt / static_cast<double>(pipe_n));
            }
        }
        const double p50 = compute_stats(pipe_times).p50;
        res.bf16_us = p50 * 1e6;
        res.bf16_gbps = (bf16_bytes_per_launch / 1e9) / p50;

        // Secondary single-dispatch CB timing
        std::vector<double> single_times;
        for (int it = 0; it < 10; ++it) {
            const uint32_t base_idx = static_cast<uint32_t>((it % n_batches) * batch);
            GemvParams gp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                          static_cast<uint32_t>(rows * k), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoGemvBf16];
                [enc setBuffer:pool.bf16Buf offset:0 atIndex:0];
                [enc setBuffer:xBuf offset:0 atIndex:1];
                [enc setBuffer:yBuf offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0) single_times.push_back(dt);
            }
        }
        res.bf16_single_us = compute_stats(single_times).p50 * 1e6;
    }

    {
        // Sustained GPU clock warmup for F11
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.psoGemvF11];
            [enc setBuffer:pool.f11Buf offset:0 atIndex:0];
            [enc setBuffer:pool.escBuf offset:0 atIndex:1];
            [enc setBuffer:xBuf offset:0 atIndex:2];
            for (int w = 0; w < warmup_dispatches; ++w) {
                const uint32_t base_idx = static_cast<uint32_t>((w % n_batches) * batch);
                F11GemvParams fp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(pool.expert_bytes), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                [enc setBuffer:yBuf offset:static_cast<NSUInteger>(w % pipe_n) * y_bytes atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        std::vector<double> pipe_times;
        for (int it = 0; it < 5; ++it) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoGemvF11];
                [enc setBuffer:pool.f11Buf offset:0 atIndex:0];
                [enc setBuffer:pool.escBuf offset:0 atIndex:1];
                [enc setBuffer:xBuf offset:0 atIndex:2];
                for (int p = 0; p < pipe_n; ++p) {
                    const uint32_t base_idx = static_cast<uint32_t>(((it * pipe_n + p) % n_batches) * batch);
                    F11GemvParams fp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                     static_cast<uint32_t>(pool.expert_bytes), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                    [enc setBuffer:yBuf offset:static_cast<NSUInteger>(p) * y_bytes atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0) pipe_times.push_back(dt / static_cast<double>(pipe_n));
            }
        }
        const double p50 = compute_stats(pipe_times).p50;
        res.f11_us = p50 * 1e6;
        res.f11_dram_gbps = (f11_bytes_per_launch / 1e9) / p50;
        res.f11_equiv_gbps = (bf16_bytes_per_launch / 1e9) / p50;
        res.speedup = (res.bf16_us > 0) ? (res.bf16_us / res.f11_us) : 0.0;

        std::vector<double> single_times;
        for (int it = 0; it < 10; ++it) {
            const uint32_t base_idx = static_cast<uint32_t>((it % n_batches) * batch);
            F11GemvParams fp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                             static_cast<uint32_t>(pool.expert_bytes), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoGemvF11];
                [enc setBuffer:pool.f11Buf offset:0 atIndex:0];
                [enc setBuffer:pool.escBuf offset:0 atIndex:1];
                [enc setBuffer:xBuf offset:0 atIndex:2];
                [enc setBuffer:yBuf offset:0 atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const double dt = [cb GPUEndTime] - [cb GPUStartTime];
                if (dt > 0) single_times.push_back(dt);
            }
        }
        res.f11_single_us = compute_stats(single_times).p50 * 1e6;
    }

    printf("%-28s | BF16: %7.1f us (%6.1f GB/s) | F11 (%.1f%% exc): %7.1f us (DRAM %6.1f / BF16-eq %6.1f GB/s) | %.2fx\n",
           label, res.bf16_us, res.bf16_gbps, res.f11_exc_pct, res.f11_us,
           res.f11_dram_gbps, res.f11_equiv_gbps, res.speedup);
    return res;
}

std::string run_suite_gemv(const MetalCtx& ctx, BenchSummary& sum) {
    run_correctness_gate(ctx);
    printf("=== Suite 3B: Cold-DRAM Qwen4-35B-A3B BF16 vs Lossless F11 GEMV (Pipelined Steady-State) ===\n");

    std::vector<GemvBenchResult> results;
    // 1. lm_head [248320, 2048] (2 matrices = 1.90 GiB BF16, pipe=4)
    results.push_back(bench_gemv_case(ctx, "lm_head [248320,2048]", 2, 1, 248320, 2048, 0.015, true, 4));
    // 2. 8x gate_up [1024, 2048] (192 matrices = 768 MiB BF16, 24 batches, pipe=24)
    results.push_back(bench_gemv_case(ctx, "8x gate_up [1024,2048]", 192, 8, 1024, 2048, 0.015, true, 24));
    // 3. 8x gate_up high-exc (~10% outliers)
    results.push_back(bench_gemv_case(ctx, "8x gate_up ~10% exc", 192, 8, 1024, 2048, 0.100, false, 24,
                                      results[1].bf16_us, results[1].bf16_gbps, results[1].bf16_single_us));
    // 4. 8x down [2048, 512] (384 matrices = 768 MiB BF16, 48 batches, pipe=48)
    results.push_back(bench_gemv_case(ctx, "8x down [2048,512]", 384, 8, 2048, 512, 0.015, true, 48));
    // 5. dense proj [6144, 2048] (32 matrices = 768 MiB BF16, pipe=32)
    results.push_back(bench_gemv_case(ctx, "dense [6144,2048]", 32, 1, 6144, 2048, 0.015, true, 32));

    sum.lm_head_bf16_gbps = results[0].bf16_gbps;
    sum.lm_head_f11_dram_gbps = results[0].f11_dram_gbps;
    sum.lm_head_f11_equiv_gbps = results[0].f11_equiv_gbps;
    sum.gate_up_bf16_gbps = results[1].bf16_gbps;
    sum.gate_up_f11_dram_gbps = results[1].f11_dram_gbps;
    sum.gate_up_f11_equiv_gbps = results[1].f11_equiv_gbps;
    sum.gate_up_f11_hi_equiv_gbps = results[2].f11_equiv_gbps;
    sum.down_bf16_gbps = results[3].bf16_gbps;
    sum.down_f11_dram_gbps = results[3].f11_dram_gbps;
    sum.down_f11_equiv_gbps = results[3].f11_equiv_gbps;
    sum.dense_bf16_gbps = results[4].bf16_gbps;
    sum.dense_f11_equiv_gbps = results[4].f11_equiv_gbps;

    // Exact Lxx.f11 cache slot / SSD miss transfer vs dense+RecK + synthetic exc bytes
    const uint64_t f11_slot_bytes = f11::expert_block_bytes(1024, 2048) + f11::expert_block_bytes(2048, 512);
    const double gu_bytes = f11::expert_block_bytes(1024, 2048) + 1024.0 * 2048.0 * (results[1].f11_exc_pct / 100.0);
    const double dn_bytes = f11::expert_block_bytes(2048, 512) + 2048.0 * 512.0 * (results[3].f11_exc_pct / 100.0);
    sum.avg_f11_expert_bytes = gu_bytes + dn_bytes;
    printf("F11 expert size : Lxx.f11 slot = %llu B (%.2f MiB, streamed/cache) | w/ %.2f%% synth esc = %.0f B (%.2f MiB; exc.bin resident)\n\n",
           f11_slot_bytes, f11_slot_bytes / double(1ULL << 20), results[1].f11_exc_pct,
           sum.avg_f11_expert_bytes, sum.avg_f11_expert_bytes / double(1ULL << 20));

    std::vector<std::string> arr;
    for (const auto& r : results) {
        arr.push_back(json_obj({
            {"label", json_escape(r.label)},
            {"batch", std::to_string(r.batch)},
            {"rows", std::to_string(r.rows)},
            {"k", std::to_string(r.k)},
            {"bf16_p50_us", json_num(r.bf16_us, 2)},
            {"bf16_single_us", json_num(r.bf16_single_us, 2)},
            {"bf16_gbps", json_num(r.bf16_gbps, 2)},
            {"f11_p50_us", json_num(r.f11_us, 2)},
            {"f11_single_us", json_num(r.f11_single_us, 2)},
            {"f11_dram_gbps", json_num(r.f11_dram_gbps, 2)},
            {"f11_bf16_equiv_gbps", json_num(r.f11_equiv_gbps, 2)},
            {"speedup_vs_bf16", json_num(r.speedup, 3)},
            {"f11_exc_pct", json_num(r.f11_exc_pct, 2)},
        }, 8));
    }
    return json_obj({
        {"correctness_gate", json_escape("PASS")},
        {"measured_f11_expert_bytes", json_num(sum.avg_f11_expert_bytes, 0)},
        {"benchmarks", json_arr(arr, 6)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 4: Cold NVMe SSD Streaming (pread F_NOCACHE vs MTLIOCommandQueue)
// -----------------------------------------------------------------------------

void allocate_cold_prng_file(const std::string& path, int file_gb, uint64_t seed, double* out_write_gbps = nullptr) {
    const uint64_t file_bytes = static_cast<uint64_t>(file_gb) << 30;
    const uint64_t kChunkWrite = 16ULL << 20;
    int wfd = open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (wfd < 0) {
        perror("FATAL: open scratch io file for write");
        exit(1);
    }
    fcntl(wfd, F_NOCACHE, 1);
    std::vector<uint64_t> wbuf(kChunkWrite / sizeof(uint64_t));
    SplitMix64 rng(seed);
    for (size_t i = 0; i < wbuf.size(); ++i) wbuf[i] = rng.next();

    auto t0 = Clock::now();
    uint64_t written = 0;
    while (written < file_bytes) {
        const ssize_t n = write(wfd, wbuf.data(), kChunkWrite);
        if (n != static_cast<ssize_t>(kChunkWrite)) {
            perror("FATAL: write scratch io file");
            exit(1);
        }
        written += n;
        wbuf[0] ^= written;
    }
    fsync(wfd);
    const double dt = sec_since(t0);
    close(wfd);
    const double gbps = (file_bytes / 1e9) / dt;
    if (out_write_gbps) *out_write_gbps = gbps;
    printf("Allocated %d GiB F_NOCACHE PRNG file + fsync in %.2f s (%.2f GB/s)\n", file_gb, dt, gbps);
    // Allow NVMe SLC write cache to settle before cold read measurements.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

bool pread_full(int fd, void* buf, size_t len, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

std::vector<uint64_t> build_shuffled_offsets(uint64_t slice_start, uint64_t slice_len, uint64_t blk_bytes,
                                             uint64_t align, uint64_t seed) {
    const uint64_t blk_aligned = ((blk_bytes + align - 1ULL) / align) * align;
    const size_t cnt = static_cast<size_t>(slice_len / blk_aligned);
    std::vector<uint64_t> offs(cnt);
    for (size_t i = 0; i < cnt; ++i) offs[i] = slice_start + static_cast<uint64_t>(i) * blk_aligned;
    SplitMix64 rng(seed);
    for (size_t i = cnt; i > 1; --i) {
        const size_t j = static_cast<size_t>(rng.next() % i);
        std::swap(offs[i - 1], offs[j]);
    }
    return offs;
}

std::string run_suite_ssd(const MetalCtx& ctx, const std::string& pread_file, const std::string& io_dir,
                          int file_gb, BenchSummary& sum) {
    printf("=== Suite 4: Cold NVMe SSD Streaming (Isolated pread F_NOCACHE vs MTLIOCommandQueue) ===\n");
    const uint64_t file_bytes = static_cast<uint64_t>(file_gb) << 30;
    allocate_cold_prng_file(pread_file, file_gb, 0xf00dbabe12345678ULL, &sum.ssd_write_gbps);

    int rfd = open(pread_file.c_str(), O_RDONLY);
    if (rfd < 0) {
        perror("FATAL: open pread_file for read");
        exit(1);
    }
    fcntl(rfd, F_NOCACHE, 1);
    fcntl(rfd, F_RDAHEAD, 0);

    // 4a. pread(F_NOCACHE) Sequential (2 GiB slices, threads = 1, 4, 8, 16)
    std::vector<std::string> seq_json;
    {
        const uint64_t seq_bytes = std::min<uint64_t>(2ULL << 30, file_bytes);
        const uint64_t kSeqChunk = 4ULL << 20;
        const int nchunks = static_cast<int>(seq_bytes / kSeqChunk);
        const int tlist[] = {1, 4, 8, 16};
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const int nt = tlist[s_idx];
            const uint64_t base_off = (static_cast<uint64_t>(s_idx) * seq_bytes) % file_bytes;
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            auto t0 = Clock::now();
            std::vector<std::thread> th;
            for (int t = 0; t < nt; ++t) {
                th.emplace_back([&]() {
                    uint8_t* buf = static_cast<uint8_t*>(aligned_alloc(16384, (kSeqChunk + 16383ULL) & ~16383ULL));
                    for (;;) {
                        const int c = next.fetch_add(1, std::memory_order_relaxed);
                        if (c >= nchunks) break;
                        const off_t off = static_cast<off_t>((base_off + static_cast<uint64_t>(c) * kSeqChunk) % file_bytes);
                        if (!pread_full(rfd, buf, kSeqChunk, off)) ok.store(false);
                    }
                    free(buf);
                });
            }
            for (auto& x : th) x.join();
            const double dt = sec_since(t0);
            if (!ok.load()) {
                fprintf(stderr, "FATAL: pread sequential failed\n");
                exit(1);
            }
            const double gbps = (seq_bytes / 1e9) / dt;
            sum.ssd_seq_peak_gbps = std::max(sum.ssd_seq_peak_gbps, gbps);
            printf("pread(F_NOCACHE) Sequential 4MiB %2dT : %.2f GB/s\n", nt, gbps);
            seq_json.push_back(json_obj({
                {"threads", std::to_string(nt)},
                {"gbps", json_num(gbps, 2)},
            }, 8));
        }
    }

    // Helper for pread random block throughput (exact multiple of nthreads eliminates tail wave distortion)
    auto run_pread_rand = [&](uint64_t blk_bytes, int nthreads, uint64_t total_target, uint64_t seed) -> double {
        const uint64_t max_blk_off = (file_bytes - blk_bytes) / 4096ULL;
        const int raw_n = std::max(1, static_cast<int>(total_target / blk_bytes));
        const int nreads = ((raw_n + nthreads - 1) / nthreads) * nthreads;
        std::vector<uint64_t> offs(nreads);
        SplitMix64 rng(seed);
        for (int i = 0; i < nreads; ++i) offs[i] = (rng.next() % max_blk_off) * 4096ULL;

        std::atomic<int> next{0};
        std::atomic<bool> ok{true};
        auto t0 = Clock::now();
        std::vector<std::thread> th;
        for (int t = 0; t < nthreads; ++t) {
            th.emplace_back([&]() {
                uint8_t* buf = static_cast<uint8_t*>(aligned_alloc(16384, (blk_bytes + 16383ULL) & ~16383ULL));
                for (;;) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= nreads) break;
                    if (!pread_full(rfd, buf, blk_bytes, static_cast<off_t>(offs[i]))) {
                        ok.store(false);
                    }
                }
                free(buf);
            });
        }
        for (auto& x : th) x.join();
        const double dt = sec_since(t0);
        if (!ok.load()) {
            fprintf(stderr, "FATAL: pread random failed (size=%llu)\n", blk_bytes);
            exit(1);
        }
        return (static_cast<double>(nreads) * blk_bytes / 1e9) / dt;
    };

    auto run_pread_rand_p50 = [&](uint64_t blk_bytes, int nthreads, uint64_t total_target, uint64_t seed_base) -> double {
        std::vector<double> vals;
        vals.reserve(3);
        for (int pass = 0; pass < 3; ++pass) {
            vals.push_back(run_pread_rand(blk_bytes, nthreads, total_target, seed_base + static_cast<uint64_t>(pass) * 0x10001ULL));
        }
        return compute_stats(vals).p50;
    };

    // 4b. pread(F_NOCACHE, F_RDAHEAD=0) Random Expert Reads (median of 3 passes)
    const uint64_t kOneGiB = 1ULL << 30;
    const uint64_t k2MiB = 2ULL << 20;
    const uint64_t k417MiB = 4374528ULL;  // F11 full expert (gate_up + down)
    const int qds[] = {1, 2, 4, 8, 16, 32};

    std::vector<std::string> qd2_json, qd417_json;
    printf("\npread(F_NOCACHE) Random QD Sweep (~1 GiB/pass, p50 of 3 passes):\n");
    for (int i = 0; i < 6; ++i) {
        const int qd = qds[i];
        const double g2 = run_pread_rand_p50(k2MiB, qd, kOneGiB, 0x1000 + qd);
        const double g4 = run_pread_rand_p50(k417MiB, qd, kOneGiB, 0x2000 + qd);
        if (g4 > sum.pread_417_best_gbps) {
            sum.pread_417_best_gbps = g4;
            sum.pread_417_best_qd = qd;
        }
        printf("  QD=%2d | 2.00 MiB: %5.2f GB/s | 4.17 MiB (F11 expert): %5.2f GB/s\n", qd, g2, g4);
        qd2_json.push_back(json_obj({{"qd", std::to_string(qd)}, {"gbps", json_num(g2, 2)}}, 8));
        qd417_json.push_back(json_obj({{"qd", std::to_string(qd)}, {"gbps", json_num(g4, 2)}}, 8));
    }

    // Qwen4 block size sweep at QD=16 (median of 3 passes)
    struct SzCase { const char* name; uint64_t bytes; };
    const SzCase szs[] = {
        {"1.41 MiB (F11 down)", 1474560ULL},
        {"2.00 MiB (calib std)", 2097152ULL},
        {"2.77 MiB (F11 gate_up)", 2899968ULL},
        {"4.17 MiB (F11 expert)", 4374528ULL},
        {"6.00 MiB (BF16 expert)", 6291456ULL},
    };
    std::vector<std::string> sz_json;
    printf("\npread(F_NOCACHE) Expert Size Sweep @ QD=16 (p50 of 3 passes):\n");
    for (int i = 0; i < 5; ++i) {
        const double g = run_pread_rand_p50(szs[i].bytes, 16, kOneGiB, 0x3000 + i);
        printf("  %-24s : %5.2f GB/s\n", szs[i].name, g);
        sz_json.push_back(json_obj({
            {"name", json_escape(szs[i].name)},
            {"bytes", std::to_string(szs[i].bytes)},
            {"gbps", json_num(g, 2)},
        }, 8));
    }

    // Exact calib.cu D protocol: 1 warmup + 5 passes of 1 GiB @ 2 MiB, QD=16 -> top-2 mean
    std::vector<double> calib_passes;
    run_pread_rand(k2MiB, 16, kOneGiB, 0x9999);  // warmup
    for (int p = 0; p < 5; ++p) {
        calib_passes.push_back(run_pread_rand(k2MiB, 16, kOneGiB, 0xa000 + p));
    }
    auto sorted_cp = calib_passes;
    std::sort(sorted_cp.begin(), sorted_cp.end());
    sum.calib_d_gbps = (sorted_cp[3] + sorted_cp[4]) * 0.5;
    printf("\ncalib.cu D protocol (2 MiB, QD=16, top-2 of 5): %.2f GB/s (passes: %.2f %.2f %.2f %.2f %.2f)\n",
           sum.calib_d_gbps, calib_passes[0], calib_passes[1], calib_passes[2], calib_passes[3], calib_passes[4]);

    // 4c. Small Random Reads (4 KiB, 16 KiB) & 16x4 KiB N-gram Batch
    auto run_small_rand = [&](uint64_t sz, const char* label) -> Stats {
        const uint64_t max_blk = (file_bytes - sz) / 4096ULL;
        uint8_t* buf = static_cast<uint8_t*>(aligned_alloc(16384, (sz + 16383ULL) & ~16383ULL));
        SplitMix64 rng(0x4000 + sz);
        std::vector<double> ms;
        for (int i = 0; i < 256; ++i) {
            const off_t off = static_cast<off_t>((rng.next() % max_blk) * 4096ULL);
            auto t0 = Clock::now();
            if (!pread_full(rfd, buf, sz, off)) {
                fprintf(stderr, "FATAL: small pread failed\n");
                exit(1);
            }
            ms.push_back(sec_since(t0) * 1e3);
        }
        free(buf);
        Stats st = compute_stats(ms);
        printf("pread(F_NOCACHE) %-6s 1T (256x) : p50 %.4f ms | p95 %.4f ms | p99 %.4f ms | %.0f IOPS\n",
               label, st.p50, st.p95, st.p99, 1e3 / st.mean);
        return st;
    };
    Stats st4k = run_small_rand(4096, "4KiB");
    Stats st16k = run_small_rand(16384, "16KiB");
    sum.calib_t0_ms = st4k.p50;

    // 16 concurrent 4 KiB N-gram reads across 16 persistent worker threads (100 batches)
    Stats st_ng_pread;
    {
        constexpr int kNgPer = 16;
        constexpr int kBatches = 100;
        const uint64_t max_blk = (file_bytes - 4096) / 4096ULL;
        SplitMix64 rng(0x5000);
        std::vector<off_t> batch_offs(kBatches * kNgPer);
        for (auto& o : batch_offs) o = static_cast<off_t>((rng.next() % max_blk) * 4096ULL);

        std::mutex mu;
        std::condition_variable cv_go, cv_done;
        int cur_batch = -1;
        int finished = 0;
        bool stop = false;
        std::atomic<bool> ok{true};
        std::vector<std::thread> workers;
        for (int tid = 0; tid < kNgPer; ++tid) {
            workers.emplace_back([&, tid]() {
                uint8_t* buf = static_cast<uint8_t*>(aligned_alloc(16384, 16384));
                int last_seen = -1;
                for (;;) {
                    int b = -1;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || cur_batch != last_seen; });
                        if (stop) break;
                        b = cur_batch;
                        last_seen = b;
                    }
                    if (!pread_full(rfd, buf, 4096, batch_offs[b * kNgPer + tid])) ok.store(false);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (++finished == kNgPer) cv_done.notify_one();
                    }
                }
                free(buf);
            });
        }
        std::vector<double> bms;
        for (int b = 0; b < kBatches; ++b) {
            auto t0 = Clock::now();
            {
                std::lock_guard<std::mutex> lk(mu);
                finished = 0;
                cur_batch = b;
            }
            cv_go.notify_all();
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return finished == kNgPer; });
            }
            bms.push_back(sec_since(t0) * 1e3);
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto& w : workers) w.join();
        if (!ok.load()) {
            fprintf(stderr, "FATAL: pread N-gram batch failed\n");
            exit(1);
        }
        st_ng_pread = compute_stats(bms);
        sum.pread_ngram_p50_ms = st_ng_pread.p50;
        sum.pread_ngram_p95_ms = st_ng_pread.p95;
        printf("pread(F_NOCACHE) N-gram 16x4KiB (100x) : p50 %.4f ms | p95 %.4f ms | p99 %.4f ms\n",
               st_ng_pread.p50, st_ng_pread.p95, st_ng_pread.p99);
    }

    // 4d. MTLIOCommandQueue Benchmarks & UBC Cache Pollution Check (Dedicated Disjoint File)
    std::string mtlio_json = "{}";
    if (ctx.mtlio_supported) {
        printf("\n--- MTLIOCommandQueue (Dedicated Cold File, Disjoint Fisher-Yates Slices) ---\n");
        const int mtlio_gb = (file_gb >= 8) ? 20 : std::max(file_gb, 4);
        const uint64_t mtlio_bytes = static_cast<uint64_t>(mtlio_gb) << 30;
        TempFileGuard mtlio_guard;
        mtlio_guard.path = io_dir + "/stbl_phase0_mtlio.bin";
        allocate_cold_prng_file(mtlio_guard.path, mtlio_gb, 0xcafebabe87654321ULL);

        MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        ioDesc.maxCommandBufferCount = 64;
        ioDesc.maxCommandsInFlight = 64;
        NSError* err = nil;
        id<MTLIOCommandQueue> ioq = [ctx.device newIOCommandQueueWithDescriptor:ioDesc error:&err];
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mtlio_guard.path.c_str()]];
        id<MTLIOFileHandle> fh = [ctx.device newIOFileHandleWithURL:url error:&err];
        if (!ioq || !fh) {
            fprintf(stderr, "WARN: MTLIO init failed: %s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
        } else {
            uint64_t mtlio_cursor = 0;
            auto take_slice = [&](uint64_t len) -> uint64_t {
                if (mtlio_cursor + len > mtlio_bytes) {
                    fprintf(stderr, "WARN: MTLIO slice wrapped (mtlio_gb=%d too small for disjoint sweep)\n", mtlio_gb);
                    mtlio_cursor = 0;
                }
                const uint64_t s = mtlio_cursor;
                mtlio_cursor += len;
                return s;
            };

            auto run_mtlio_slice = [&](uint64_t blk_bytes, int qd, bool batched_cb, bool use_private,
                                       uint64_t slice_start, uint64_t slice_len, uint64_t seed) -> double {
                const uint64_t slot_stride = (blk_bytes + 4095ULL) & ~4095ULL;
                MTLResourceOptions opt = use_private ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
                id<MTLBuffer> ringBuf = [ctx.device newBufferWithLength:slot_stride * qd options:opt];
                std::vector<uint64_t> offs = build_shuffled_offsets(slice_start, slice_len, blk_bytes, 4096ULL, seed);
                const int nreads = static_cast<int>(offs.size());

                IoSlotState slot_state(qd);
                IoSlotState* st = &slot_state;

                auto t0 = Clock::now();
                if (!batched_cb) {
                    for (int i = 0; i < nreads; ++i) {
                        int slot = -1;
                        {
                            std::unique_lock<std::mutex> lk(st->mu);
                            st->cv.wait(lk, [&]() { return !st->free_slots.empty(); });
                            slot = st->free_slots.back();
                            st->free_slots.pop_back();
                        }
                        @autoreleasepool {
                            id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
                            [cb loadBuffer:ringBuf
                                    offset:(static_cast<NSUInteger>(slot) * slot_stride)
                                      size:blk_bytes
                              sourceHandle:fh
                        sourceHandleOffset:offs[i]];
                            [cb addCompletedHandler:^(id<MTLIOCommandBuffer> doneCb) {
                                if (doneCb.status != MTLIOStatusComplete) {
                                    st->io_errs.fetch_add(1, std::memory_order_relaxed);
                                }
                                std::lock_guard<std::mutex> lk(st->mu);
                                st->free_slots.push_back(slot);
                                st->cv.notify_one();
                            }];
                            [cb commit];
                        }
                    }
                    std::unique_lock<std::mutex> lk(st->mu);
                    st->cv.wait(lk, [&]() { return static_cast<int>(st->free_slots.size()) == qd; });
                } else {
                    for (int base = 0; base < nreads; base += qd) {
                        const int cnt = std::min(qd, nreads - base);
                        @autoreleasepool {
                            id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
                            for (int k = 0; k < cnt; ++k) {
                                [cb loadBuffer:ringBuf
                                        offset:(static_cast<NSUInteger>(k) * slot_stride)
                                          size:blk_bytes
                                  sourceHandle:fh
                            sourceHandleOffset:offs[base + k]];
                            }
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status != MTLIOStatusComplete) st->io_errs.fetch_add(1);
                        }
                    }
                }
                const double dt = sec_since(t0);
                if (st->io_errs.load() > 0) {
                    fprintf(stderr, "FATAL: MTLIO encountered %d errors\n", st->io_errs.load());
                    exit(1);
                }
                return (static_cast<double>(nreads) * blk_bytes / 1e9) / dt;
            };

            // UBC Cache Pollution Test FIRST on [0 .. 1 GiB)
            double ubc_p1_gbps = 0, ubc_p2_gbps = 0, ubc_delta_ext_mb = 0, ubc_delta_fp_mb = 0;
            {
                const uint64_t ubc_slice = take_slice(kOneGiB);
                const uint64_t k4M = 4ULL << 20;
                const int nreads = 256;
                id<MTLBuffer> ringBuf = [ctx.device newBufferWithLength:k4M * 16 options:MTLResourceStorageModeShared];

                auto run_ubc_pass = [&](const std::vector<uint64_t>& offs) -> double {
                    IoSlotState slot_state(16);
                    IoSlotState* st = &slot_state;
                    auto t0 = Clock::now();
                    for (int i = 0; i < nreads; ++i) {
                        int slot = -1;
                        {
                            std::unique_lock<std::mutex> lk(st->mu);
                            st->cv.wait(lk, [&]() { return !st->free_slots.empty(); });
                            slot = st->free_slots.back();
                            st->free_slots.pop_back();
                        }
                        @autoreleasepool {
                            id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
                            [cb loadBuffer:ringBuf offset:static_cast<NSUInteger>(slot) * k4M size:k4M sourceHandle:fh sourceHandleOffset:offs[i]];
                            [cb addCompletedHandler:^(id<MTLIOCommandBuffer>) {
                                std::lock_guard<std::mutex> lk(st->mu);
                                st->free_slots.push_back(slot);
                                st->cv.notify_one();
                            }];
                            [cb commit];
                        }
                    }
                    std::unique_lock<std::mutex> lk(st->mu);
                    st->cv.wait(lk, [&]() { return st->free_slots.size() == 16; });
                    return (static_cast<double>(nreads) * k4M / 1e9) / sec_since(t0);
                };

                std::vector<uint64_t> offs(nreads);
                for (int i = 0; i < nreads; ++i) offs[i] = ubc_slice + static_cast<uint64_t>(i) * k4M;
                VmSnapshot vm0 = sample_vm();
                ubc_p1_gbps = run_ubc_pass(offs);
                VmSnapshot vm1 = sample_vm();
                ubc_p2_gbps = run_ubc_pass(offs);
                ubc_delta_ext_mb = (static_cast<double>(vm1.external_bytes) - static_cast<double>(vm0.external_bytes)) / (1024.0 * 1024.0);
                ubc_delta_fp_mb = (static_cast<double>(vm1.phys_footprint_bytes) - static_cast<double>(vm0.phys_footprint_bytes)) / (1024.0 * 1024.0);
                sum.mtlio_populates_ubc = (ubc_p2_gbps > ubc_p1_gbps * 1.35) || (ubc_delta_ext_mb > 400.0);
                printf("MTLIO UBC Check (1GiB same slice): Pass1 %.2f GB/s -> Pass2 %.2f GB/s | dExternal %.1f MiB, dFootprint %.1f MiB -> %s\n",
                       ubc_p1_gbps, ubc_p2_gbps, ubc_delta_ext_mb, ubc_delta_fp_mb,
                       sum.mtlio_populates_ubc ? "POPULATES UBC" : "BYPASSES UBC");
            }

            // MTLIO QD Sweep across strictly disjoint 1 GiB cold slices
            const int mqds[] = {1, 4, 8, 16, 32};
            std::vector<std::string> mqd_json;
            printf("MTLIO Cold Random QD Sweep (Disjoint 1 GiB Fisher-Yates Slices):\n");
            for (int i = 0; i < 5; ++i) {
                const int qd = mqds[i];
                const uint64_t sl2 = take_slice(kOneGiB);
                const double m2 = run_mtlio_slice(k2MiB, qd, false, false, sl2, kOneGiB, 0x6000 + qd);
                const uint64_t sl4m = take_slice(kOneGiB);
                const double m4 = run_mtlio_slice(k417MiB, qd, false, false, sl4m, kOneGiB, 0x7000 + qd);
                const uint64_t sl4b = take_slice(kOneGiB);
                const double m4_bat = run_mtlio_slice(k417MiB, qd, true, false, sl4b, kOneGiB, 0x8000 + qd);
                if (m4 > sum.mtlio_417_best_gbps) {
                    sum.mtlio_417_best_gbps = m4;
                    sum.mtlio_417_best_qd = qd;
                }
                if (m4_bat > sum.mtlio_417_best_gbps) {
                    sum.mtlio_417_best_gbps = m4_bat;
                    sum.mtlio_417_best_qd = qd;
                }
                printf("  QD=%2d | 2.00 MiB (MultiCB): %5.2f GB/s | 4.17 MiB (MultiCB): %5.2f GB/s | 4.17 MiB (BatchedCB): %5.2f GB/s\n",
                       qd, m2, m4, m4_bat);
                mqd_json.push_back(json_obj({
                    {"qd", std::to_string(qd)},
                    {"gbps_2mib_multicb", json_num(m2, 2)},
                    {"gbps_417mib_multicb", json_num(m4, 2)},
                    {"gbps_417mib_batchedcb", json_num(m4_bat, 2)},
                }, 10));
            }
            const uint64_t sl_priv = take_slice(kOneGiB);
            const double m4_priv = run_mtlio_slice(k417MiB, 16, false, true, sl_priv, kOneGiB, 0x8888);
            printf("  QD=16 | 4.17 MiB StorageModePrivate (Cold): %5.2f GB/s\n", m4_priv);

            // MTLIO N-gram 16x4KiB batch on disjoint slice
            Stats st_ng_mtlio;
            {
                constexpr int kNgPer = 16;
                constexpr int kBatches = 100;
                const uint64_t sl_ng = take_slice(kOneGiB);
                std::vector<uint64_t> ng_offs = build_shuffled_offsets(sl_ng, kOneGiB, 4096ULL, 4096ULL, 0x5555);
                id<MTLBuffer> ngBuf = [ctx.device newBufferWithLength:kNgPer * 4096 options:MTLResourceStorageModeShared];
                std::vector<double> bms;
                size_t idx = 0;
                for (int b = 0; b < kBatches; ++b) {
                    auto t0 = Clock::now();
                    @autoreleasepool {
                        id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
                        for (int k = 0; k < kNgPer; ++k) {
                            [cb loadBuffer:ngBuf offset:k * 4096 size:4096 sourceHandle:fh sourceHandleOffset:ng_offs[idx++]];
                        }
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    bms.push_back(sec_since(t0) * 1e3);
                }
                st_ng_mtlio = compute_stats(bms);
                sum.mtlio_ngram_p50_ms = st_ng_mtlio.p50;
                sum.mtlio_ngram_p95_ms = st_ng_mtlio.p95;
                printf("MTLIO N-gram 16x4KiB (100x cold) : p50 %.4f ms | p95 %.4f ms | p99 %.4f ms\n",
                       st_ng_mtlio.p50, st_ng_mtlio.p95, st_ng_mtlio.p99);
            }

            mtlio_json = json_obj({
                {"ubc_pass1_gbps", json_num(ubc_p1_gbps, 2)},
                {"ubc_pass2_gbps", json_num(ubc_p2_gbps, 2)},
                {"ubc_delta_external_mib", json_num(ubc_delta_ext_mb, 1)},
                {"ubc_delta_footprint_mib", json_num(ubc_delta_fp_mb, 1)},
                {"populates_ubc", sum.mtlio_populates_ubc ? "true" : "false"},
                {"private_417mib_qd16_gbps", json_num(m4_priv, 2)},
                {"qd_sweep", json_arr(mqd_json, 8)},
                {"ngram_16x4k_p50_ms", json_num(st_ng_mtlio.p50, 4)},
                {"ngram_16x4k_p95_ms", json_num(st_ng_mtlio.p95, 4)},
                {"ngram_16x4k_p99_ms", json_num(st_ng_mtlio.p99, 4)},
            }, 6);
        }
        // Release MTLIO handle/file cleanly before returning so UBC pages are reclaimed.
    }
    close(rfd);
    printf("\n");

    return json_obj({
        {"write_nocache_gbps", json_num(sum.ssd_write_gbps, 2)},
        {"pread_sequential", json_arr(seq_json, 6)},
        {"pread_random_2mib_qd", json_arr(qd2_json, 6)},
        {"pread_random_417mib_qd", json_arr(qd417_json, 6)},
        {"pread_expert_sizes_qd16", json_arr(sz_json, 6)},
        {"calib_d_top2_gbps", json_num(sum.calib_d_gbps, 2)},
        {"pread_4k_p50_ms", json_num(st4k.p50, 4)},
        {"pread_4k_p95_ms", json_num(st4k.p95, 4)},
        {"pread_4k_p99_ms", json_num(st4k.p99, 4)},
        {"pread_16k_p50_ms", json_num(st16k.p50, 4)},
        {"pread_16k_p95_ms", json_num(st16k.p95, 4)},
        {"pread_ngram_16x4k_p50_ms", json_num(st_ng_pread.p50, 4)},
        {"pread_ngram_16x4k_p95_ms", json_num(st_ng_pread.p95, 4)},
        {"pread_ngram_16x4k_p99_ms", json_num(st_ng_pread.p99, 4)},
        {"mtlio", mtlio_json},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 5: Unified Memory & SSD Contention
// -----------------------------------------------------------------------------

std::string run_suite_contention(const MetalCtx& ctx, const std::string& pread_file, const std::string& io_dir,
                                 int file_gb, BenchSummary& sum) {
    printf("=== Suite 5: Compute + Cold SSD / CPU Unified Memory Contention ===\n");
    constexpr double kDurSec = 3.0;
    const uint64_t file_bytes = static_cast<uint64_t>(file_gb) << 30;
    const uint64_t k417MiB = 4374528ULL;
    const int pread_qd = 16;  // STBL_URING_DEPTH=16 aligned with 15 CPU cores
    const int mtlio_qd = (sum.mtlio_417_best_qd > 0) ? sum.mtlio_417_best_qd : 16;

    // Cold pool of 192 x [1024, 2048] (768 MiB BF16 / 531 MiB F11)
    const int n_pool = 192;
    const int batch = 8;
    const int rows = 1024;
    const int k = 2048;
    constexpr int kGpuPipe = 16;
    EncodedPool pool = build_pool(ctx.device, n_pool, rows, k, 0.015, 0x24681357ULL, true);
    id<MTLBuffer> xBuf = [ctx.device newBufferWithLength:static_cast<size_t>(batch) * k * 4 options:MTLResourceStorageModeShared];
    const size_t y_half_bytes = static_cast<size_t>(kGpuPipe) * batch * rows * 4;
    id<MTLBuffer> yBuf = [ctx.device newBufferWithLength:2 * y_half_bytes options:MTLResourceStorageModeShared];
    {
        float* xp = static_cast<float*>([xBuf contents]);
        SplitMix64 rng(0x99991111ULL);
        for (size_t i = 0; i < static_cast<size_t>(batch) * k; ++i) xp[i] = static_cast<float>(rng.uniform01() * 2.0 - 1.0);
    }

    const double bf16_bytes = static_cast<double>(batch) * rows * k * 2.0;

    auto gpu_worker = [&](bool use_f11, std::atomic<bool>& go, std::atomic<bool>& stop,
                          double& out_equiv_gbps, double& out_dur_s) {
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        const int n_batches = n_pool / batch;
        MTLSize grid = MTLSizeMake((rows + 15) / 16, batch, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        uint64_t dispatches = 0;
        uint64_t seq = 0;
        id<MTLCommandBuffer> prev_cb = nil;
        auto t0 = Clock::now();
        while (!stop.load(std::memory_order_relaxed)) {
            @autoreleasepool {
                const NSUInteger y_half_off = static_cast<NSUInteger>(seq & 1ULL) * y_half_bytes;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (use_f11) {
                    [enc setComputePipelineState:ctx.psoGemvF11];
                    [enc setBuffer:pool.f11Buf offset:0 atIndex:0];
                    [enc setBuffer:pool.escBuf offset:0 atIndex:1];
                    [enc setBuffer:xBuf offset:0 atIndex:2];
                    for (int p = 0; p < kGpuPipe; ++p) {
                        const uint32_t base_idx = static_cast<uint32_t>(((seq * kGpuPipe + p) % n_batches) * batch);
                        F11GemvParams fp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                         static_cast<uint32_t>(pool.expert_bytes), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                        [enc setBuffer:yBuf offset:(y_half_off + static_cast<NSUInteger>(p) * batch * rows * 4) atIndex:3];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    }
                } else {
                    [enc setComputePipelineState:ctx.psoGemvBf16];
                    [enc setBuffer:pool.bf16Buf offset:0 atIndex:0];
                    [enc setBuffer:xBuf offset:0 atIndex:1];
                    for (int p = 0; p < kGpuPipe; ++p) {
                        const uint32_t base_idx = static_cast<uint32_t>(((seq * kGpuPipe + p) % n_batches) * batch);
                        GemvParams gp{static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                      static_cast<uint32_t>(rows * k), static_cast<uint32_t>(rows), static_cast<uint32_t>(k), base_idx};
                        [enc setBuffer:yBuf offset:(y_half_off + static_cast<NSUInteger>(p) * batch * rows * 4) atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    }
                }
                [enc endEncoding];
                [cb commit];
                if (prev_cb != nil) {
                    [prev_cb waitUntilCompleted];
                }
                prev_cb = cb;
            }
            dispatches += kGpuPipe;
            ++seq;
        }
        if (prev_cb != nil) {
            [prev_cb waitUntilCompleted];
        }
        out_dur_s = sec_since(t0);
        out_equiv_gbps = (static_cast<double>(dispatches) * bf16_bytes / 1e9) / out_dur_s;
    };

    int rfd = open(pread_file.c_str(), O_RDONLY);
    fcntl(rfd, F_NOCACHE, 1);
    fcntl(rfd, F_RDAHEAD, 0);

    auto pread_worker = [&](std::atomic<bool>& go, std::atomic<bool>& stop,
                            double& out_gbps, double& out_dur_s) {
        const uint64_t max_blk = (file_bytes - k417MiB) / 4096ULL;
        std::atomic<uint64_t> bytes_read{0};
        std::vector<std::thread> th;
        std::atomic<int> ready{0};
        for (int t = 0; t < pread_qd; ++t) {
            th.emplace_back([&, t]() {
                uint8_t* buf = static_cast<uint8_t*>(aligned_alloc(16384, (k417MiB + 16383ULL) & ~16383ULL));
                SplitMix64 rng(0x11110000ULL + t * 97);
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                while (!stop.load(std::memory_order_relaxed)) {
                    const off_t off = static_cast<off_t>((rng.next() % max_blk) * 4096ULL);
                    if (pread_full(rfd, buf, k417MiB, off)) {
                        bytes_read.fetch_add(k417MiB, std::memory_order_relaxed);
                    }
                }
                free(buf);
            });
        }
        while (ready.load() < pread_qd) std::this_thread::yield();
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        auto t0 = Clock::now();
        for (auto& x : th) x.join();
        out_dur_s = sec_since(t0);
        out_gbps = (static_cast<double>(bytes_read.load()) / 1e9) / out_dur_s;
    };

    const size_t kCpuBuf = 256ULL << 20;
    uint8_t* c_src = static_cast<uint8_t*>(aligned_alloc(16384, kCpuBuf));
    uint8_t* c_dst = static_cast<uint8_t*>(aligned_alloc(16384, kCpuBuf));
    for (size_t i = 0; i < kCpuBuf; i += 4096) c_src[i] = c_dst[i] = 1;

    auto cpu_copy_worker = [&](std::atomic<bool>& go, std::atomic<bool>& stop,
                               double& out_gbps, double& out_dur_s) {
        constexpr int kCpuT = 8;
        std::atomic<uint64_t> bytes_moved{0};
        std::vector<std::thread> th;
        const size_t chunk = kCpuBuf / kCpuT;
        for (int t = 0; t < kCpuT; ++t) {
            th.emplace_back([&, t]() {
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                while (!stop.load(std::memory_order_relaxed)) {
                    memcpy(c_dst + t * chunk, c_src + t * chunk, chunk);
                    bytes_moved.fetch_add(2ULL * chunk, std::memory_order_relaxed);
                }
            });
        }
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        auto t0 = Clock::now();
        for (auto& x : th) x.join();
        out_dur_s = sec_since(t0);
        out_gbps = (static_cast<double>(bytes_moved.load()) / 1e9) / out_dur_s;
    };

    auto run_arm_timer = [&](std::atomic<bool>& go, std::atomic<bool>& stop) {
        go.store(true, std::memory_order_release);
        for (int ms = 0; ms < static_cast<int>(kDurSec * 1000) && !stop.load(std::memory_order_acquire); ms += 20) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        stop.store(true, std::memory_order_release);
    };

    // Solo baselines (GPU double-buffered, pread on isolated file, CPU memcpy)
    double solo_gpu_bf16 = 0, solo_gpu_f11 = 0, solo_pread = 0, solo_mtlio = 0, solo_cpu = 0;
    double d_unused = 0, solo_mtlio_dur_s = 0, ov_b_dur_s = 0;
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tg(gpu_worker, false, std::ref(go), std::ref(stop), std::ref(solo_gpu_bf16), std::ref(d_unused));
        run_arm_timer(go, stop); tg.join();
    }
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tg(gpu_worker, true, std::ref(go), std::ref(stop), std::ref(solo_gpu_f11), std::ref(d_unused));
        run_arm_timer(go, stop); tg.join();
    }
    {
        VmSnapshot vm0 = sample_vm();
        std::atomic<bool> go{false}, stop{false};
        std::thread ts(pread_worker, std::ref(go), std::ref(stop), std::ref(solo_pread), std::ref(d_unused));
        run_arm_timer(go, stop); ts.join();
        VmSnapshot vm1 = sample_vm();
        sum.solo_pread_dext_mb = (static_cast<double>(vm1.external_bytes) - static_cast<double>(vm0.external_bytes)) / (1024.0 * 1024.0);
    }
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tc(cpu_copy_worker, std::ref(go), std::ref(stop), std::ref(solo_cpu), std::ref(d_unused));
        run_arm_timer(go, stop); tc.join();
    }

    // pread & CPU Overlaps
    double ov_a_gpu = 0, ov_a_ssd = 0;
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tg(gpu_worker, true, std::ref(go), std::ref(stop), std::ref(ov_a_gpu), std::ref(d_unused));
        std::thread ts(pread_worker, std::ref(go), std::ref(stop), std::ref(ov_a_ssd), std::ref(d_unused));
        run_arm_timer(go, stop); tg.join(); ts.join();
    }
    double ov_c_gpu = 0, ov_c_cpu = 0;
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tg(gpu_worker, true, std::ref(go), std::ref(stop), std::ref(ov_c_gpu), std::ref(d_unused));
        std::thread tc(cpu_copy_worker, std::ref(go), std::ref(stop), std::ref(ov_c_cpu), std::ref(d_unused));
        run_arm_timer(go, stop); tg.join(); tc.join();
    }
    double ov_d_gpu = 0, ov_d_ssd = 0;
    {
        std::atomic<bool> go{false}, stop{false};
        std::thread tg(gpu_worker, false, std::ref(go), std::ref(stop), std::ref(ov_d_gpu), std::ref(d_unused));
        std::thread ts(pread_worker, std::ref(go), std::ref(stop), std::ref(ov_d_ssd), std::ref(d_unused));
        run_arm_timer(go, stop); tg.join(); ts.join();
    }
    close(rfd);

    // Isolated MTLIO Solo + Overlap B using a dedicated 20 GiB cold file (10 GiB disjoint halves)
    double ov_b_gpu = 0, ov_b_ssd = 0;
    bool ran_mtlio_ov = false;
    if (ctx.mtlio_supported) {
        const int mtlio_ov_gb = (file_gb >= 8) ? 20 : std::max(file_gb * 2, 4);
        const uint64_t half_bytes = (static_cast<uint64_t>(mtlio_ov_gb / 2)) << 30;
        TempFileGuard mtlio_ov_guard;
        mtlio_ov_guard.path = io_dir + "/stbl_phase0_mtlio_ov.bin";
        allocate_cold_prng_file(mtlio_ov_guard.path, mtlio_ov_gb, 0xfacefeed99887766ULL);

        MTLIOCommandQueueDescriptor* ioDesc = [MTLIOCommandQueueDescriptor new];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        ioDesc.maxCommandBufferCount = 64;
        ioDesc.maxCommandsInFlight = 64;
        NSError* err = nil;
        id<MTLIOCommandQueue> ioq = [ctx.device newIOCommandQueueWithDescriptor:ioDesc error:&err];
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mtlio_ov_guard.path.c_str()]];
        id<MTLIOFileHandle> fh = [ctx.device newIOFileHandleWithURL:url error:&err];
        if (ioq && fh) {
            ran_mtlio_ov = true;
            auto mtlio_cold_worker = [&](uint64_t slice_start, uint64_t seed,
                                         std::atomic<bool>& go, std::atomic<bool>& stop,
                                         double& out_gbps, double& out_dur_s) {
                const uint64_t slot_stride = (k417MiB + 4095ULL) & ~4095ULL;
                id<MTLBuffer> ringBuf = [ctx.device newBufferWithLength:slot_stride * mtlio_qd options:MTLResourceStorageModeShared];
                std::vector<uint64_t> offs = build_shuffled_offsets(slice_start, half_bytes, k417MiB, 4096ULL, seed);
                IoSlotState slot_state(mtlio_qd);
                IoSlotState* st = &slot_state;
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                auto t0 = Clock::now();
                for (size_t i = 0; i < offs.size() && !stop.load(std::memory_order_relaxed); ++i) {
                    int slot = -1;
                    {
                        std::unique_lock<std::mutex> lk(st->mu);
                        st->cv.wait(lk, [&]() { return !st->free_slots.empty() || stop.load(std::memory_order_relaxed); });
                        if (stop.load(std::memory_order_relaxed)) break;
                        slot = st->free_slots.back();
                        st->free_slots.pop_back();
                    }
                    @autoreleasepool {
                        id<MTLIOCommandBuffer> cb = [ioq commandBuffer];
                        [cb loadBuffer:ringBuf offset:static_cast<NSUInteger>(slot) * slot_stride size:k417MiB sourceHandle:fh sourceHandleOffset:offs[i]];
                        [cb addCompletedHandler:^(id<MTLIOCommandBuffer> doneCb) {
                            if (doneCb.status == MTLIOStatusComplete) {
                                st->bytes_read.fetch_add(k417MiB, std::memory_order_relaxed);
                            }
                            std::lock_guard<std::mutex> lk(st->mu);
                            st->free_slots.push_back(slot);
                            st->cv.notify_one();
                        }];
                        [cb commit];
                    }
                }
                {
                    std::unique_lock<std::mutex> lk(st->mu);
                    st->cv.wait(lk, [&]() { return static_cast<int>(st->free_slots.size()) == mtlio_qd; });
                }
                out_dur_s = sec_since(t0);
                out_gbps = (static_cast<double>(st->bytes_read.load()) / 1e9) / out_dur_s;
                stop.store(true, std::memory_order_release);
            };

            {
                std::atomic<bool> go{false}, stop{false};
                std::thread tm(mtlio_cold_worker, 0ULL, 0x22220000ULL, std::ref(go), std::ref(stop), std::ref(solo_mtlio), std::ref(solo_mtlio_dur_s));
                run_arm_timer(go, stop); tm.join();
            }
            {
                std::atomic<bool> go{false}, stop{false};
                std::thread tg(gpu_worker, true, std::ref(go), std::ref(stop), std::ref(ov_b_gpu), std::ref(d_unused));
                std::thread tm(mtlio_cold_worker, half_bytes, 0x33330000ULL, std::ref(go), std::ref(stop), std::ref(ov_b_ssd), std::ref(ov_b_dur_s));
                run_arm_timer(go, stop); tg.join(); tm.join();
            }
        }
    }

    sum.solo_gpu_bf16_gbps = solo_gpu_bf16;
    sum.solo_gpu_f11_equiv_gbps = solo_gpu_f11;
    sum.solo_ssd_pread_gbps = solo_pread;
    sum.solo_ssd_mtlio_gbps = solo_mtlio;

    printf("Solo GPU BF16 (8x gate_up)   : %6.2f GB/s\n", solo_gpu_bf16);
    printf("Solo GPU F11  (BF16-equiv)   : %6.2f GB/s\n", solo_gpu_f11);
    printf("Solo SSD pread(F_NOCACHE %2dT): %6.2f GB/s (3.00s, dExternal %.1f MiB)\n",
           pread_qd, solo_pread, sum.solo_pread_dext_mb);
    if (ran_mtlio_ov) printf("Solo SSD MTLIO Cold (QD=%2d)  : %6.2f GB/s (%.2fs, 10 GiB half-slice)\n", mtlio_qd, solo_mtlio, solo_mtlio_dur_s);
    printf("Solo CPU memcpy (8T)         : %6.2f GB/s\n\n", solo_cpu);

    auto pct = [](double v, double base) { return base > 0 ? 100.0 * v / base : 0.0; };
    sum.ov_pread_gpu_pct = pct(ov_a_gpu, solo_gpu_f11);
    sum.ov_pread_ssd_pct = pct(ov_a_ssd, solo_pread);
    sum.ov_pread_ssd_gbps = ov_a_ssd;
    sum.ov_mtlio_gpu_pct = pct(ov_b_gpu, solo_gpu_f11);
    sum.ov_mtlio_ssd_pct = pct(ov_b_ssd, solo_mtlio);
    sum.ov_mtlio_ssd_gbps = ov_b_ssd;
    sum.ov_cpu_gpu_pct = pct(ov_c_gpu, solo_gpu_f11);
    sum.ov_bf16_gpu_pct = pct(ov_d_gpu, solo_gpu_bf16);
    sum.ov_bf16_ssd_gbps = ov_d_ssd;

    printf("Overlap A (GPU F11 + pread)  : GPU %6.2f GB/s (%5.1f%%) | SSD %5.2f GB/s (%5.1f%%)\n",
           ov_a_gpu, sum.ov_pread_gpu_pct, ov_a_ssd, sum.ov_pread_ssd_pct);
    if (ran_mtlio_ov) {
        printf("Overlap B (GPU F11 + MTLIO)  : GPU %6.2f GB/s (%5.1f%%) | SSD %5.2f GB/s (%5.1f%%) [%.2fs]\n",
               ov_b_gpu, sum.ov_mtlio_gpu_pct, ov_b_ssd, sum.ov_mtlio_ssd_pct, ov_b_dur_s);
    }
    printf("Overlap C (GPU F11 + CPU 8T) : GPU %6.2f GB/s (%5.1f%%) | CPU %5.2f GB/s (%5.1f%%)\n",
           ov_c_gpu, sum.ov_cpu_gpu_pct, ov_c_cpu, pct(ov_c_cpu, solo_cpu));
    printf("Overlap D (GPU BF16 + pread) : GPU %6.2f GB/s (%5.1f%%) | SSD %5.2f GB/s (%5.1f%%)\n\n",
           ov_d_gpu, sum.ov_bf16_gpu_pct, ov_d_ssd, pct(ov_d_ssd, solo_pread));

    free(c_src);
    free(c_dst);

    return json_obj({
        {"solo_gpu_bf16_gbps", json_num(solo_gpu_bf16, 2)},
        {"solo_gpu_f11_equiv_gbps", json_num(solo_gpu_f11, 2)},
        {"solo_ssd_pread_gbps", json_num(solo_pread, 2)},
        {"solo_ssd_pread_delta_external_mib", json_num(sum.solo_pread_dext_mb, 1)},
        {"solo_ssd_mtlio_gbps", json_num(solo_mtlio, 2)},
        {"solo_ssd_mtlio_dur_s", json_num(solo_mtlio_dur_s, 3)},
        {"solo_cpu_copy_gbps", json_num(solo_cpu, 2)},
        {"overlap_a_f11_pread_gpu_gbps", json_num(ov_a_gpu, 2)},
        {"overlap_a_f11_pread_gpu_pct", json_num(sum.ov_pread_gpu_pct, 1)},
        {"overlap_a_f11_pread_ssd_gbps", json_num(ov_a_ssd, 2)},
        {"overlap_a_f11_pread_ssd_pct", json_num(sum.ov_pread_ssd_pct, 1)},
        {"overlap_b_f11_mtlio_gpu_gbps", json_num(ov_b_gpu, 2)},
        {"overlap_b_f11_mtlio_gpu_pct", json_num(sum.ov_mtlio_gpu_pct, 1)},
        {"overlap_b_f11_mtlio_ssd_gbps", json_num(ov_b_ssd, 2)},
        {"overlap_b_f11_mtlio_ssd_pct", json_num(sum.ov_mtlio_ssd_pct, 1)},
        {"overlap_b_dur_s", json_num(ov_b_dur_s, 3)},
        {"overlap_c_f11_cpu_gpu_gbps", json_num(ov_c_gpu, 2)},
        {"overlap_c_f11_cpu_gpu_pct", json_num(sum.ov_cpu_gpu_pct, 1)},
        {"overlap_c_f11_cpu_copy_gbps", json_num(ov_c_cpu, 2)},
        {"overlap_d_bf16_pread_gpu_gbps", json_num(ov_d_gpu, 2)},
        {"overlap_d_bf16_pread_gpu_pct", json_num(sum.ov_bf16_gpu_pct, 1)},
        {"overlap_d_bf16_pread_ssd_gbps", json_num(ov_d_ssd, 2)},
        {"overlap_d_bf16_pread_ssd_pct", json_num(pct(ov_d_ssd, solo_pread), 1)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 6: Synchronization & Dispatch Overhead
// -----------------------------------------------------------------------------

std::string run_suite_overhead(const MetalCtx& ctx, BenchSummary& sum) {
    printf("=== Suite 6: Synchronization & Metal Dispatch Overhead ===\n");

    // 1. wake_us: exact calib_wake() port (200 handovers)
    Stats st_wake;
    {
        std::mutex mu;
        std::condition_variable cv;
        int turn = 0;
        std::vector<double> us;
        Clock::time_point sent;
        std::thread other([&]() {
            for (int i = 0; i < 200; ++i) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return turn == 1; });
                us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - sent).count());
                turn = 0;
                cv.notify_all();
            }
        });
        for (int i = 0; i < 200; ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            {
                std::lock_guard<std::mutex> lk(mu);
                turn = 1;
                sent = Clock::now();
            }
            cv.notify_all();
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return turn == 0; });
        }
        other.join();
        st_wake = compute_stats(us);
        sum.wake_us_p50 = st_wake.p50;
        printf("Thread wake_us (200x)        : p50 %6.1f us | p95 %6.1f us | p99 %6.1f us\n",
               st_wake.p50, st_wake.p95, st_wake.p99);
    }

    id<MTLBuffer> nopBuf = [ctx.device newBufferWithLength:64 options:MTLResourceStorageModeShared];

    // 2. Sync single nop_kernel round-trip (500 reps)
    Stats st_sync;
    {
        std::vector<double> us;
        for (int i = 0; i < 550; ++i) {
            @autoreleasepool {
                auto t0 = Clock::now();
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoNop];
                [enc setBuffer:nopBuf offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (i >= 50) us.push_back(sec_since(t0) * 1e6);
            }
        }
        st_sync = compute_stats(us);
        sum.sync_nop_us_p50 = st_sync.p50;
        printf("Metal sync nop CB (500x)     : p50 %6.1f us | p95 %6.1f us | p99 %6.1f us\n",
               st_sync.p50, st_sync.p95, st_sync.p99);
    }

    // 3. Pipelined dispatch: 2 warmup + 10 timed p50 for (1 CB x 400 dispatches) and (40 CB x 10 dispatches)
    double one_cb_ms = 0, forty_cb_ms = 0;
    {
        std::vector<double> one_ms, forty_ms;
        for (int it = 0; it < 12; ++it) {
            auto t0 = Clock::now();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoNop];
                [enc setBuffer:nopBuf offset:0 atIndex:0];
                for (int d = 0; d < 400; ++d) {
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            const double dt_ms = sec_since(t0) * 1e3;
            if (it >= 2) one_ms.push_back(dt_ms);
        }
        one_cb_ms = compute_stats(one_ms).p50;
        sum.pipe_nop_us = (one_cb_ms * 1e3) / 400.0;

        for (int it = 0; it < 12; ++it) {
            auto t1 = Clock::now();
            @autoreleasepool {
                id<MTLCommandBuffer> last = nil;
                for (int c = 0; c < 40; ++c) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ctx.psoNop];
                    [enc setBuffer:nopBuf offset:0 atIndex:0];
                    for (int d = 0; d < 10; ++d) {
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    last = cb;
                }
                [last waitUntilCompleted];
            }
            const double dt_ms = sec_since(t1) * 1e3;
            if (it >= 2) forty_ms.push_back(dt_ms);
        }
        forty_cb_ms = compute_stats(forty_ms).p50;
        printf("Metal 1 CB x 400 dispatches  : %6.3f ms p50 (%.2f us/dispatch)\n", one_cb_ms, sum.pipe_nop_us);
        printf("Metal 40 CB x 10 dispatches  : %6.3f ms p50 (%.2f us/dispatch)\n", forty_cb_ms, (forty_cb_ms * 1e3) / 400.0);
    }

    // 4. MTLSharedEvent commit -> GPU signal -> CPU wait (200 reps)
    Stats st_ev;
    {
        id<MTLSharedEvent> ev = [ctx.device newSharedEvent];
        std::vector<double> us;
        uint64_t seq = 1;
        for (int i = 0; i < 220; ++i) {
            @autoreleasepool {
                const uint64_t val = seq++;
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx.psoNop];
                [enc setBuffer:nopBuf offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [cb encodeSignalEvent:ev value:val];
                auto t0 = Clock::now();
                [cb commit];
                [ev waitUntilSignaledValue:val timeoutMS:5000];
                if (i >= 20) us.push_back(sec_since(t0) * 1e6);
            }
        }
        st_ev = compute_stats(us);
        sum.shared_event_us_p50 = st_ev.p50;
        printf("MTLSharedEvent commit->wait  : p50 %6.1f us | p95 %6.1f us | p99 %6.1f us\n\n",
               st_ev.p50, st_ev.p95, st_ev.p99);
    }

    return json_obj({
        {"wake_us_p50", json_num(st_wake.p50, 2)},
        {"wake_us_p95", json_num(st_wake.p95, 2)},
        {"wake_us_p99", json_num(st_wake.p99, 2)},
        {"sync_nop_us_p50", json_num(st_sync.p50, 2)},
        {"sync_nop_us_p95", json_num(st_sync.p95, 2)},
        {"sync_nop_us_p99", json_num(st_sync.p99, 2)},
        {"pipe_1cb_400_total_ms", json_num(one_cb_ms, 3)},
        {"pipe_1cb_400_us_per_dispatch", json_num(sum.pipe_nop_us, 2)},
        {"pipe_40cb_10_total_ms", json_num(forty_cb_ms, 3)},
        {"pipe_40cb_10_us_per_dispatch", json_num((forty_cb_ms * 1e3) / 400.0, 2)},
        {"shared_event_us_p50", json_num(st_ev.p50, 2)},
        {"shared_event_us_p95", json_num(st_ev.p95, 2)},
        {"shared_event_us_p99", json_num(st_ev.p99, 2)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Suite 7: Qwen4-35B-A3B Derived Calib, Memory Budget & Roofline Model
// -----------------------------------------------------------------------------

std::string run_suite_model(const BenchSummary& sum) {
    printf("=== Suite 7: Qwen4-35B-A3B BF16/F11 Derived Model & Roofline ===\n");

    const double d_calib = sum.calib_d_gbps > 0 ? sum.calib_d_gbps : 6.0;
    const double d_solo = sum.pread_417_best_gbps > 0 ? sum.pread_417_best_gbps : d_calib;
    const double d_overlap = sum.ov_pread_ssd_gbps > 0 ? sum.ov_pread_ssd_gbps : d_solo;
    const double d_ov_bf16 = sum.ov_bf16_ssd_gbps > 0 ? sum.ov_bf16_ssd_gbps : d_overlap;
    const double b_dev = sum.lm_head_bf16_gbps > 0 ? sum.lm_head_bf16_gbps : sum.gpu_read_shared_gbps;
    const double gpu_read = sum.gpu_read_shared_gbps > 0 ? sum.gpu_read_shared_gbps : b_dev;

    // Exact Lxx.f11 cache slot / SSD miss transfer size (stbl/core/f11_store.cu: m->L[il].xs.slot)
    const double f11_slot_bytes = static_cast<double>(
        f11::expert_block_bytes(1024, 2048) + f11::expert_block_bytes(2048, 512));  // 4,374,528 B = 4.17 MiB
    const double bf16_exp_bytes = 6291456.0;  // 6.00 MiB

    // Comparison against calib.h reference (DGX Spark)
    printf("Calib Comparison (M5 Pro vs calib.h Spark Ref):\n");
    printf("  disk_gbps  : %.2f GB/s (ref 10.72 GB/s)\n", d_calib);
    printf("  t0_ms      : %.4f ms (ref 0.3500 ms)\n", sum.calib_t0_ms);
    printf("  b_dev_gbps : %.1f GB/s BF16 lm_head [248320,2048] | %.1f GB/s F11 BF16-eq (ref 240 GB/s)\n",
           b_dev, sum.lm_head_f11_equiv_gbps);
    printf("  wake_us    : %.1f us (ref 145.0 us)\n\n", sum.wake_us_p50);

    // STBLarge knobs.cu derivation using exact Lxx.f11 slot bytes (exc.bin stays resident in memory)
    constexpr double kRefExpertBytes = 18800640.0;
    constexpr double kRefDiskBps = 10.72e9;
    constexpr double kPfWindow = 5.0 * kRefExpertBytes / kRefDiskBps;
    constexpr double kSpecWindow = 32.0 * kRefExpertBytes / kRefDiskBps;
    const int kLayers = 40, kExperts = 256, kTopk = 8;
    const int knob_spec_topk = kTopk;
    const int knob_pf_verify = 2 * kTopk;
    const int knob_prefetch = std::max(1, static_cast<int>(std::lround(kPfWindow * (d_calib * 1e9) / f11_slot_bytes)));
    const int knob_spec_cap = std::max(1, static_cast<int>(std::lround(kSpecWindow * (d_calib * 1e9) / f11_slot_bytes)));
    const int knob_evict_tail = std::max(128, static_cast<int>(std::lround(static_cast<double>(kLayers) * kExperts / 15.0 / 128.0)) * 128);
    const int knob_evict_long = 4 * knob_evict_tail;

    printf("Derived STBLarge Knobs (knobs.cu for Qwen4-35B-A3B F11 @ D=%.2f GB/s, slot=%.2f MiB):\n",
           d_calib, f11_slot_bytes / double(1ULL << 20));
    printf("  STBL_SPEC_TOPK=%d | STBL_PREFETCH_VERIFY=%d | STBL_PREFETCH=%d | STBL_SPEC_CAP=%d | STBL_EVICT_TAIL=%d | STBL_EVICT_LONG_TAIL=%d\n\n",
           knob_spec_topk, knob_pf_verify, knob_prefetch, knob_spec_cap, knob_evict_tail, knob_evict_long);

    // Memory budget grounded in recommendedMaxWorkingSetSize (37.44 GiB) & maxBufferLength (28.08 GiB)
    // Resident 5.00 GiB = f11res (2.51 GiB / 2.70 GB) + BF16 lm_head [248320,2048] (0.95 GiB / 1.017 GB)
    //                    + global exc.bin (0.82 GiB / 0.88 GB from model.json 46.8 - 45.92 GB)
    //                    + routers/norms/MTP/misc (~0.72 GiB); embed_tokens row-streamed from SSD.
    const double rec_ws_gib = sum.rec_max_ws > 0 ? (sum.rec_max_ws / double(1ULL << 30)) : 37.44;
    const double max_buf_gib = sum.max_buf_len > 0 ? (sum.max_buf_len / double(1ULL << 30)) : 28.08;
    const double resident_gib = 5.0;
    const double kv_state_gib = 2.5;   // KV cache + GDN recurrent state
    const double scratch_gib = 2.0;    // I/O staging + GPU scratch + N-gram row cache
    const double cache_budget_gib = std::max(0.0, rec_ws_gib - resident_gib - kv_state_gib - scratch_gib);
    const int total_experts = kLayers * kExperts;  // 10240 main experts
    const int fit_slots = static_cast<int>(std::floor((cache_budget_gib * double(1ULL << 30)) / f11_slot_bytes));
    const double cache_pct = 100.0 * fit_slots / total_experts;

    printf("Grounded 48 GiB Budget (recMaxWorkingSet=%.2f GiB, maxBuffer=%.2f GiB):\n", rec_ws_gib, max_buf_gib);
    printf("  Resident 5.0 GiB (f11res 2.51 + lm_head 0.95 + exc.bin 0.82 + routers/MTP/misc 0.72) | embed row-streamed\n");
    printf("  KV/GDN: %.1f GiB | Scratch/IO/Ngram: %.1f GiB\n", kv_state_gib, scratch_gib);
    printf("  Available Expert Cache : %.2f GiB -> %d / %d F11 slots (%.1f%% @ 4.17 MiB/slot)\n\n",
           cache_budget_gib, fit_slots, total_experts, cache_pct);

    // 100% cache-hit memory-bandwidth ceiling (Qwen4-35B-A3B exact active bytes/token):
    //   1. Resident linear weights: f11res (2.70 GB compressed) ~ 3.86 GB BF16-eq
    //   2. lm_head [248320, 2048] BF16: 1.017 GB (always BF16)
    //   3. Routers (40 * 256 * 2048 * 2 = 0.042 GB) + GDN state R/W (30 * 2 * 32 * 128 * 128 * 4 = 0.126 GB) = 0.168 GB
    //   4. Routed experts (320 active): 2.013 GB BF16, or ~1.426 GB F11 DRAM (4,374,528 B slot + ~2.6% real exc.bin bytes)
    const double active_f11res_bf16_gb = 3.86;
    const double active_f11res_dram_gb = 2.70;
    const double active_lm_head_bf16_gb = (248320.0 * 2048.0 * 2.0) / 1e9;  // 1.017 GB
    const double active_misc_gb = (40.0 * 256.0 * 2048.0 * 2.0 + 30.0 * 2.0 * 32.0 * 128.0 * 128.0 * 4.0) / 1e9;  // 0.168 GB
    const double active_exp_bf16_gb = 320.0 * bf16_exp_bytes / 1e9;  // 2.013 GB
    const double active_exp_f11_dram_gb = 320.0 * (f11_slot_bytes + 3145728.0 * 0.026) / 1e9;  // 1.426 GB

    const double res_bw_bf16 = sum.dense_bf16_gbps > 0 ? sum.dense_bf16_gbps : b_dev;
    const double res_bw_f11 = sum.dense_f11_equiv_gbps > 0 ? sum.dense_f11_equiv_gbps : res_bw_bf16;
    const double exp_bw_bf16 = 0.67 * sum.gate_up_bf16_gbps + 0.33 * sum.down_bf16_gbps;
    const double exp_bw_f11 = 0.67 * sum.gate_up_f11_equiv_gbps + 0.33 * sum.down_f11_equiv_gbps;

    const double tok_s_100hit_bf16 = 1.0 / (active_f11res_bf16_gb / std::max(1.0, res_bw_bf16) +
                                            active_lm_head_bf16_gb / std::max(1.0, b_dev) +
                                            active_misc_gb / std::max(1.0, gpu_read) +
                                            active_exp_bf16_gb / std::max(1.0, exp_bw_bf16));
    const double tok_s_100hit_f11 = 1.0 / (active_f11res_bf16_gb / std::max(1.0, res_bw_f11) +
                                           active_lm_head_bf16_gb / std::max(1.0, b_dev) +
                                           active_misc_gb / std::max(1.0, gpu_read) +
                                           active_exp_bf16_gb / std::max(1.0, exp_bw_f11));
    // Phase 2 theoretical DRAM-bound ceiling when branchless F11 reaches 95% of gpu_read DRAM bandwidth:
    const double tok_s_100hit_f11_bw_bound = 1.0 / ((active_f11res_dram_gb + active_exp_f11_dram_gb) / (0.95 * std::max(1.0, gpu_read)) +
                                                    active_lm_head_bf16_gb / std::max(1.0, b_dev) +
                                                    active_misc_gb / std::max(1.0, gpu_read));

    printf("100%% Cache-Hit DRAM Bandwidth Ceiling (f11res+lm_head+misc+experts, no SSD stall):\n");
    printf("  BF16 (exp %.1f GB/s, res %.1f, lm_head %.1f) : %.1f tok/s\n", exp_bw_bf16, res_bw_bf16, b_dev, tok_s_100hit_bf16);
    printf("  Phase 0 Scalar F11 (exp %.1f, res %.1f eq)        : %.1f tok/s\n", exp_bw_f11, res_bw_f11, tok_s_100hit_f11);
    printf("  Phase 2 F11 BW-Bound (@95%% DRAM = %.1f GB/s)   : %.1f tok/s\n\n", 0.95 * gpu_read, tok_s_100hit_f11_bw_bound);

    // Clamped overlap GPU retentions (solo variance above 100% never inflates coupled ceiling beyond solo)
    const double f11_ret = std::clamp(sum.ov_pread_gpu_pct > 0 ? sum.ov_pread_gpu_pct / 100.0 : 0.95, 0.1, 1.0);
    const double bf16_ret = std::clamp(sum.ov_bf16_gpu_pct > 0 ? sum.ov_bf16_gpu_pct / 100.0 : 0.95, 0.1, 1.0);

    // Roofline across cache hit rates (SSD transfers 4.17 MiB Lxx.f11 slot per F11 miss)
    const int hit_rates[] = {0, 50, 70, 80, 85, 90, 95};
    std::vector<std::string> roof_json;
    printf("SSD-Bound & Coupled Roofline vs Expert Cache Hit Rate:\n");
    printf("  Hit%% | F11 SSD MB/tok | F11 Solo(%.2fGB/s) | F11 Overlap(%.2fGB/s) | BF16 Overlap(%.2fGB/s) | Ph2 F11 BW-Cap\n",
           d_solo, d_overlap, d_ov_bf16);
    for (int hr : hit_rates) {
        const double miss = 1.0 - hr / 100.0;
        const double f11_mb = 320.0 * miss * (f11_slot_bytes / 1e6);
        const double bf16_mb = 320.0 * miss * (bf16_exp_bytes / 1e6);
        const double f11_ssd_solo_tok = (f11_mb > 0) ? (d_solo * 1e3 / f11_mb) : tok_s_100hit_f11;
        const double f11_ssd_ov_tok = (f11_mb > 0) ? (d_overlap * 1e3 / f11_mb) : tok_s_100hit_f11;
        const double bf16_ssd_ov_tok = (bf16_mb > 0) ? (d_ov_bf16 * 1e3 / bf16_mb) : tok_s_100hit_bf16;
        // Overlapped throughput = min(clamped overlapped GPU compute, measured overlap SSD stream)
        const double f11_coupled = std::min(tok_s_100hit_f11 * f11_ret, f11_ssd_ov_tok);
        const double bf16_coupled = std::min(tok_s_100hit_bf16 * bf16_ret, bf16_ssd_ov_tok);
        const double f11_ph2_coupled = std::min(tok_s_100hit_f11_bw_bound * f11_ret, f11_ssd_ov_tok);
        printf("  %3d%% | %10.1f MB  | %14.1f tok/s | %16.1f tok/s | %16.1f tok/s | %9.1f tok/s\n",
               hr, f11_mb, std::min(tok_s_100hit_f11, f11_ssd_solo_tok), f11_coupled, bf16_coupled, f11_ph2_coupled);
        roof_json.push_back(json_obj({
            {"hit_rate_pct", std::to_string(hr)},
            {"f11_ssd_mb_per_tok", json_num(f11_mb, 1)},
            {"f11_solo_ssd_ceiling_tok_s", json_num(std::min(tok_s_100hit_f11, f11_ssd_solo_tok), 2)},
            {"f11_coupled_tok_s", json_num(f11_coupled, 2)},
            {"bf16_coupled_tok_s", json_num(bf16_coupled, 2)},
            {"f11_phase2_bw_bound_coupled_tok_s", json_num(f11_ph2_coupled, 2)},
        }, 8));
    }

    const double ng_p95 = std::min(
        sum.pread_ngram_p95_ms > 0 ? sum.pread_ngram_p95_ms : 999.0,
        sum.mtlio_ngram_p95_ms > 0 ? sum.mtlio_ngram_p95_ms : 999.0);
    printf("\nN-gram PLE Window: best 16x4KiB p95 = %.3f ms (vs ~2-4 ms early-layer GPU window)\n\n", ng_p95);

    return json_obj({
        {"calib_d_gbps", json_num(d_calib, 2)},
        {"calib_t0_ms", json_num(sum.calib_t0_ms, 4)},
        {"calib_b_dev_bf16_gbps", json_num(b_dev, 2)},
        {"calib_b_dev_f11_equiv_gbps", json_num(sum.lm_head_f11_equiv_gbps, 2)},
        {"calib_wake_us", json_num(sum.wake_us_p50, 2)},
        {"f11_slot_bytes", std::to_string(static_cast<uint64_t>(f11_slot_bytes))},
        {"knob_prefetch", std::to_string(knob_prefetch)},
        {"knob_spec_cap", std::to_string(knob_spec_cap)},
        {"knob_evict_tail", std::to_string(knob_evict_tail)},
        {"knob_evict_long_tail", std::to_string(knob_evict_long)},
        {"budget_expert_cache_gib", json_num(cache_budget_gib, 2)},
        {"budget_f11_expert_slots", std::to_string(fit_slots)},
        {"budget_f11_cache_pct", json_num(cache_pct, 1)},
        {"ceiling_100hit_bf16_tok_s", json_num(tok_s_100hit_bf16, 2)},
        {"ceiling_100hit_f11_tok_s", json_num(tok_s_100hit_f11, 2)},
        {"ceiling_100hit_f11_bw_bound_tok_s", json_num(tok_s_100hit_f11_bw_bound, 2)},
        {"f11_overlap_gpu_retention_clamped", json_num(f11_ret, 3)},
        {"bf16_overlap_gpu_retention_clamped", json_num(bf16_ret, 3)},
        {"ngram_best_p95_ms", json_num(ng_p95, 4)},
        {"roofline", json_arr(roof_json, 6)},
    }, 4);
}

// -----------------------------------------------------------------------------
// Path Resolution & Main Entry
// -----------------------------------------------------------------------------

std::string resolve_kernels(const std::string& explicit_path, const char* argv0) {
    auto exists = [](const std::string& p) {
        struct stat st{};
        return !p.empty() && stat(p.c_str(), &st) == 0;
    };
    if (exists(explicit_path)) return explicit_path;
    const char* cands[] = {
        "metal/bench/phase0_kernels.metal",
        "bench/phase0_kernels.metal",
        "phase0_kernels.metal",
    };
    for (const char* c : cands) {
        if (exists(c)) return c;
    }
    if (argv0) {
        std::string bin = argv0;
        const size_t slash = bin.find_last_of('/');
        if (slash != std::string::npos) {
            std::string dir = bin.substr(0, slash);
            if (exists(dir + "/../bench/phase0_kernels.metal")) return dir + "/../bench/phase0_kernels.metal";
            if (exists(dir + "/phase0_kernels.metal")) return dir + "/phase0_kernels.metal";
        }
    }
    return "metal/bench/phase0_kernels.metal";
}

bool want_suite(const std::string& only, const std::string& name) {
    if (only.empty()) return true;
    std::stringstream ss(only);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == name) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string kernels_arg;
    std::string io_dir = "/tmp";
    std::string json_path;
    std::string only;
    int io_file_gb = 8;
    bool keep_file = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--kernels") kernels_arg = next_val("--kernels");
        else if (a == "--io-dir") io_dir = next_val("--io-dir");
        else if (a == "--io-file-gb") io_file_gb = std::max(1, std::atoi(next_val("--io-file-gb").c_str()));
        else if (a == "--json") json_path = next_val("--json");
        else if (a == "--only") only = next_val("--only");
        else if (a == "--keep-file") keep_file = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: %s [--kernels PATH] [--io-file-gb N] [--io-dir DIR] [--json PATH] [--only CSV] [--keep-file]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }

    const std::string kernels_path = resolve_kernels(kernels_arg, argc > 0 ? argv[0] : nullptr);
    MetalCtx ctx = init_metal(kernels_path);

    TempFileGuard pread_guard;
    pread_guard.path = io_dir + "/stbl_phase0_pread.bin";
    pread_guard.keep = keep_file;

    BenchSummary sum;
    std::vector<JsonKV> root_kvs;
    root_kvs.push_back({"io_file_gb", std::to_string(io_file_gb)});

    if (want_suite(only, "device")) root_kvs.push_back({"device", run_suite_device(ctx, io_dir, sum)});
    if (want_suite(only, "memory")) root_kvs.push_back({"memory", run_suite_memory(ctx, sum)});
    if (want_suite(only, "gemv")) root_kvs.push_back({"gemv", run_suite_gemv(ctx, sum)});
    if (want_suite(only, "ssd")) root_kvs.push_back({"ssd", run_suite_ssd(ctx, pread_guard.path, io_dir, io_file_gb, sum)});
    if (want_suite(only, "contention")) {
        // Ensure scratch file exists if --only contention was called standalone
        struct stat st{};
        if (stat(pread_guard.path.c_str(), &st) != 0) {
            allocate_cold_prng_file(pread_guard.path, io_file_gb, 0xf00dbabe12345678ULL);
        }
        root_kvs.push_back({"contention", run_suite_contention(ctx, pread_guard.path, io_dir, io_file_gb, sum)});
    }
    if (want_suite(only, "overhead")) root_kvs.push_back({"overhead", run_suite_overhead(ctx, sum)});
    if (want_suite(only, "model")) root_kvs.push_back({"model", run_suite_model(sum)});

    if (!json_path.empty()) {
        std::ofstream ofs(json_path);
        if (!ofs) {
            fprintf(stderr, "FATAL: Unable to write JSON output to %s\n", json_path.c_str());
            return 1;
        }
        ofs << json_obj(root_kvs, 2) << "\n";
        printf("Saved structured JSON results to %s\n", json_path.c_str());
    }
    return 0;
}
