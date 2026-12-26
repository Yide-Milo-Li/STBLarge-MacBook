#include "vk_expert_pool.h"
#include "vk_io_uring.h"
#include "vk_runtime.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stbl_vk;

namespace {

inline uint32_t f32_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline float bf16r_cpu(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return bits_f32(u | 0x00400000u);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7fffu + lsb;
    return bits_f32(u & 0xffff0000u);
}

inline uint16_t f32_to_bf16_bits(float x) {
    return (uint16_t)(f32_bits(bf16r_cpu(x)) >> 16u);
}

inline float bf16_bits_to_f32(uint16_t h) {
    return bits_f32((uint32_t)h << 16u);
}

inline float e8m0_cpu(uint8_t s) {
    return bits_f32((uint32_t)s << 23u);
}

inline float e4m3_cpu(uint8_t c) {
    uint32_t sign = (uint32_t)(c & 0x80u) << 24u;
    uint32_t exp = (c >> 3u) & 0x0fu;
    uint32_t mant = c & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return bits_f32(sign);
        return (sign ? -1.0f : 1.0f) * (float)mant * std::ldexp(1.0f, -9);
    }
    if (exp == 15u && mant == 7u) return bits_f32(sign | 0x7fc00000u);
    return bits_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

inline float e4m3_round_cpu(float x) {
    uint32_t u = f32_bits(x);
    uint32_t sign = u & 0x80000000u;
    float ax = std::fabs(x);
    if (ax == 0.0f) return bits_f32(sign);
    if (ax >= 448.0f) return bits_f32(sign | f32_bits(448.0f));
    if (ax < 0.015625f) {
        float q = std::nearbyint(ax * 512.0f);  // default FE_TONEAREST
        return bits_f32(sign | f32_bits(q * std::ldexp(1.0f, -9)));
    }
    uint32_t abs_u = u & 0x7fffffffu;
    uint32_t lsb = (abs_u >> 20u) & 1u;
    abs_u += 0x7ffffu + lsb;
    abs_u &= 0xfff00000u;
    float res = bits_f32(abs_u);
    if (res > 448.0f) res = 448.0f;
    return bits_f32(sign | f32_bits(res));
}

inline float pow2_ceil_cpu(float t) {
    uint32_t b = f32_bits(t);
    int e = (int)((b >> 23u) & 0xffu) - 127 + (((b & 0x7fffffu) != 0u) ? 1 : 0);
    return bits_f32((uint32_t)(e + 127) << 23u);
}

static constexpr float kFp4[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline uint32_t expected_word_cpu(uint32_t idx, uint32_t seed) {
    uint32_t x = (idx ^ seed) * 0x9e3779b1u + 0x85ebca6bu;
    x ^= (x >> 13u);
    x *= 0xc2b2ae35u;
    x ^= (x >> 16u);
    return x;
}

inline uint32_t fkey_cpu(float v) {
    uint32_t b = f32_bits(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

struct DiffStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t bit_exact = 0;
    size_t total = 0;
};

DiffStats compare_arrays(const float *got, const float *ref, size_t n) {
    DiffStats s{};
    s.total = n;
    for (size_t i = 0; i < n; i++) {
        if (f32_bits(got[i]) == f32_bits(ref[i])) s.bit_exact++;
        float ad = std::fabs(got[i] - ref[i]);
        float rd = ad / std::max(1e-6f, std::fabs(ref[i]));
        if (ad > s.max_abs) s.max_abs = ad;
        if (rd > s.max_rel) s.max_rel = rd;
    }
    return s;
}

inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct GateRunner {
    int passed = 0;
    int failed = 0;

    void record(const std::string &name, bool ok, const std::string &detail) {
        if (ok) {
            passed++;
            std::cout << "[PASS] " << name << " — " << detail << "\n";
        } else {
            failed++;
            std::cout << "[FAIL] " << name << " — " << detail << "\n";
        }
    }
};

struct ScopedTempFile {
    std::string path;
    int fd = -1;
    bool created = false;
    ScopedTempFile(const std::string &dir, const std::string &prefix) {
        std::string tmpl = dir + "/" + prefix + "XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        fd = ::mkstemp(buf.data());
        if (fd < 0) {
            throw std::runtime_error("Cannot create exclusive temp file in " + dir + ": " + std::strerror(errno));
        }
        path.assign(buf.data());
        created = true;
    }
    void close_fd() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ~ScopedTempFile() {
        close_fd();
        if (created && !path.empty()) ::unlink(path.c_str());
    }
    ScopedTempFile(const ScopedTempFile &) = delete;
    ScopedTempFile &operator=(const ScopedTempFile &) = delete;
};

}  // namespace

int main(int argc, char **argv) {
    std::string spv_dir = "build/shaders";
    std::string probe_dir = ".";
    std::string cold_file;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--spv-dir" && i + 1 < argc) spv_dir = argv[++i];
        else if (std::string(argv[i]) == "--probe-dir" && i + 1 < argc) probe_dir = argv[++i];
        else if (std::string(argv[i]) == "--cold-file" && i + 1 < argc) cold_file = argv[++i];
    }

    GateRunner gate;
    VkContext ctx;
    ctx.init(0);

    std::cout << "=== STBLarge Vulkan Kernel Verification Gate ===\n";
    std::cout << "Device: " << ctx.device_name()
              << " | API: " << VK_VERSION_MAJOR(ctx.api_version()) << "."
              << VK_VERSION_MINOR(ctx.api_version()) << "."
              << VK_VERSION_PATCH(ctx.api_version())
              << " | subgroupSize=" << ctx.subgroup_size()
              << " | memFlags=0x" << std::hex << ctx.mem_type_flags() << std::dec
              << " | extHostMem=" << (ctx.has_external_host_mem() ? "YES" : "NO")
              << " (align=" << ctx.min_host_import_align() << ")"
              << " | bf16CoopMat=" << (ctx.has_bf16_coopmat() ? "YES" : "NO")
              << " | maxSSBO=" << (ctx.max_storage_range() / (1024ULL * 1024)) << " MiB\n";

    // -------------------------------------------------------------------------
    // Check 0: Budget query & post-resident expert cache slot sizing
    // -------------------------------------------------------------------------
    {
        const HeapBudget hb = ctx.query_budget();
        const double heap_gib = (double)hb.heap_size / (1024.0 * 1024.0 * 1024.0);
        const double bud_gib = (double)hb.heap_budget / (1024.0 * 1024.0 * 1024.0);
        const size_t resident_est = 15ULL * 1024 * 1024 * 1024;  // ~15 GiB resident non-expert + KV
        const size_t headroom = 4ULL * 1024 * 1024 * 1024;       // 4 GiB headroom
        const size_t expert_slot = 3ULL * (5898240ULL + 368640ULL);  // 18,800,640 B (17.93 MiB)
        const size_t slots = ctx.compute_expert_cache_slots(resident_est, expert_slot, headroom);
        const double cache_gib = (double)(slots * expert_slot) / (1024.0 * 1024.0 * 1024.0);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "heap=" << heap_gib << " GiB, budget=" << bud_gib << " GiB"
            << " -> post-resident(15 GiB)+headroom(4 GiB) slots=" << slots
            << " (" << cache_gib << " GiB, " << (100.0 * slots / 15360.0) << "% of 15,360 experts)";
        gate.record("00_budget_post_resident_sizing", hb.heap_budget > 0 && slots > 0, oss.str());
    }

    auto p_verify  = ctx.load_pipeline(spv_dir + "/verify_slot.spv", 2, 16);
    auto p_mxfp4   = ctx.load_pipeline(spv_dir + "/gemv_mxfp4.spv", 4, 16);
    auto p_fp8     = ctx.load_pipeline(spv_dir + "/gemv_fp8_block.spv", 4, 24);
    auto p_bf16    = ctx.load_pipeline(spv_dir + "/gemv_bf16.spv", 3, 16);
    auto p_actq    = ctx.load_pipeline(spv_dir + "/act_quant_fp8.spv", 2, 4);
    auto p_rms     = ctx.load_pipeline(spv_dir + "/rms_norm.spv", 3, 12);
    auto p_swiglu  = ctx.load_pipeline(spv_dir + "/swiglu.spv", 4, 12);
    auto p_rope    = ctx.load_pipeline(spv_dir + "/rope.spv", 2, 24);
    auto p_router  = ctx.load_pipeline(spv_dir + "/router_sqrt_softplus.spv", 2, 4);
    auto p_hc      = ctx.load_pipeline(spv_dir + "/hc_sinkhorn.spv", 7, 20);
    auto p_erows   = ctx.load_pipeline(spv_dir + "/engram_rows.spv", 2, 4);
    auto p_egate   = ctx.load_pipeline(spv_dir + "/engram_gate.spv", 4, 16);
    auto p_idx_sc  = ctx.load_pipeline(spv_dir + "/dsa_index_score.spv", 4, 12);
    auto p_idx_tk  = ctx.load_pipeline(spv_dir + "/dsa_index_topk.spv", 2, 12);
    auto p_dsa_att = ctx.load_pipeline(spv_dir + "/dsa_sparse_attn.spv", 6, 20);
    auto p_hc_app  = ctx.load_pipeline(spv_dir + "/hc_apply.spv", 5, 12);
    auto p_moe_sum = ctx.load_pipeline(spv_dir + "/moe_sum.spv", 3, 8);
    VkPipelineHandle p_bf16_cm{};
    if (ctx.has_bf16_coopmat()) {
        p_bf16_cm = ctx.load_pipeline(spv_dir + "/gemm_bf16_coopmat.spv", 3, 16);
    }

    // -------------------------------------------------------------------------
    // Check 1: End-to-end SSD -> io_uring O_DIRECT -> mapped VkBuffer -> GPU shader verification
    // -------------------------------------------------------------------------
    {
        const size_t probe_bytes = 64ULL * 1024 * 1024;  // 64 MiB (>3 experts)
        const uint32_t num_words = (uint32_t)(probe_bytes / 4);
        const uint32_t seed = 0x41a7c2d3u;
        ScopedTempFile tmp(probe_dir, "vk_uring_probe_");
        const std::string &path = tmp.path;

        // Generate known pattern on disk, fsync, and drop from page cache
        uint32_t expected_xor = 0;
        {
            std::vector<uint32_t> chunk(1024 * 1024);  // 4 MiB chunks
            for (uint32_t base = 0; base < num_words; base += (uint32_t)chunk.size()) {
                for (size_t i = 0; i < chunk.size(); i++) {
                    uint32_t w = expected_word_cpu(base + (uint32_t)i, seed);
                    chunk[i] = w;
                    expected_xor ^= w;
                }
                const uint8_t *p = (const uint8_t *)chunk.data();
                size_t rem = chunk.size() * 4;
                while (rem > 0) {
                    ssize_t n = ::write(tmp.fd, p, rem);
                    if (n <= 0) {
                        throw std::runtime_error("Write failed on SSD probe file");
                    }
                    p += n;
                    rem -= (size_t)n;
                }
            }
            ::fsync(tmp.fd);
            ::posix_fadvise(tmp.fd, 0, (off_t)probe_bytes, POSIX_FADV_DONTNEED);
            tmp.close_fd();
        }

        // Test both host-imported (if available) and standard mapped VkBuffer
        auto run_probe = [&](bool try_host_import, const std::string &tag) {
            VkBuf slot = ctx.alloc_buffer(probe_bytes, try_host_import);
            std::memset(slot.mapped, 0xA5, probe_bytes);
            ctx.flush(slot);

            DirectReadResult rr = uring_read_into_mapped(path, 0, slot.mapped, probe_bytes, 2 * 1024 * 1024, 16);
            ctx.flush(slot);

            const uint32_t ng = 256;
            VkBuf out = ctx.alloc_buffer(ng * 2 * sizeof(uint32_t));
            struct { uint32_t num_uvec4, seed, mode, base_word; } pc = {
                (uint32_t)(probe_bytes / 16), seed, 0u, 0u
            };
            ctx.run_sync(p_verify, {&slot, &out}, &pc, sizeof(pc), ng);
            ctx.invalidate(out);

            const uint32_t *ov = (const uint32_t *)out.mapped;
            uint32_t gpu_xor = 0;
            uint32_t gpu_bad = 0;
            for (uint32_t g = 0; g < ng; g++) {
                gpu_xor ^= ov[g * 2u + 0u];
                gpu_bad += ov[g * 2u + 1u];
            }

            const bool ok = rr.ok && gpu_bad == 0 && gpu_xor == expected_xor;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "hostImported=" << (slot.host_imported ? "YES" : "NO")
                << " mode=" << (rr.mode == DirectReadMode::DirectIntoMapped ? "DIRECT_ZERO_COPY" : "STAGED_MEMCPY")
                << " directErrno=" << rr.first_direct_errno
                << " bw=" << rr.gib_per_s << " GiB/s"
                << " gpuBadWords=" << gpu_bad
                << " xorMatch=" << (gpu_xor == expected_xor ? "EXACT" : "MISMATCH");
            gate.record(tag, ok, oss.str());

            ctx.free_buffer(out);
            ctx.free_buffer(slot);
        };

        run_probe(true, "01a_ssd_iouring_to_gpu_verify_hostimport");
        if (ctx.has_external_host_mem()) {
            run_probe(false, "01b_ssd_iouring_to_gpu_verify_vkmap");
        }

        // Optional: real cold-NVMe 512 MiB io_uring O_DIRECT read into mapped VkBuffer (read-only)
        if (!cold_file.empty()) {
            const size_t cold_bytes = 512ULL * 1024 * 1024;
            VkBuf cslot = ctx.alloc_buffer(cold_bytes, true);
            DirectReadResult cr = uring_read_into_mapped(cold_file, 0, cslot.mapped, cold_bytes, 2 * 1024 * 1024, 16);
            // Also verify GPU shader can read all 512 MiB cleanly
            const uint32_t ng = 512;
            VkBuf cout_b = ctx.alloc_buffer(ng * 2 * sizeof(uint32_t));
            struct { uint32_t num_uvec4, seed, mode, base_word; } cpc = {
                (uint32_t)(cold_bytes / 16), 0u, 1u, 0u
            };
            ctx.run_sync(p_verify, {&cslot, &cout_b}, &cpc, sizeof(cpc), ng);
            ctx.invalidate(cout_b);
            uint32_t gpu_xor = 0;
            const uint32_t *ov = (const uint32_t *)cout_b.mapped;
            for (uint32_t g = 0; g < ng; g++) gpu_xor ^= ov[g * 2u];
            // Compare GPU XOR against CPU XOR of the same mapped buffer
            uint32_t cpu_xor = 0;
            const uint32_t *cp = (const uint32_t *)cslot.mapped;
            for (size_t i = 0; i < cold_bytes / 4; i++) cpu_xor ^= cp[i];
            std::ostringstream coss;
            coss << std::fixed << std::setprecision(2)
                 << "512 MiB cold O_DIRECT QD16 mode="
                 << (cr.mode == DirectReadMode::DirectIntoMapped ? "DIRECT_ZERO_COPY" : "STAGED_MEMCPY")
                 << " bw=" << cr.gib_per_s << " GiB/s"
                 << " gpuVsCpuXor=" << (gpu_xor == cpu_xor ? "EXACT" : "MISMATCH");
            if (!cr.ok) coss << " err=" << cr.error;
            gate.record("01c_cold_nvme_512mib_iouring_to_gpu", cr.ok && gpu_xor == cpu_xor, coss.str());
            ctx.free_buffer(cout_b);
            ctx.free_buffer(cslot);
        }
    }

    // -------------------------------------------------------------------------
    // Check 2: Pure GPU streaming memory bandwidth (1 GiB VkBuffer, 5 passes)
    // -------------------------------------------------------------------------
    {
        const size_t bw_bytes = 1024ULL * 1024 * 1024;  // 1 GiB
        VkBuf big = ctx.alloc_buffer(bw_bytes, false);
        // Touch pages so allocation is faulted in before timing
        uint64_t *p64 = (uint64_t *)big.mapped;
        for (size_t i = 0; i < bw_bytes / 8; i += 512) p64[i] = i ^ 0x123456789abcdef0ULL;
        ctx.flush(big);

        const uint32_t ng = 1024;
        VkBuf out = ctx.alloc_buffer(ng * 2 * sizeof(uint32_t));
        struct { uint32_t num_uvec4, seed, mode, base_word; } pc = {
            (uint32_t)(bw_bytes / 16), 0u, 1u, 0u
        };
        // Warmup
        ctx.run_sync(p_verify, {&big, &out}, &pc, sizeof(pc), ng);

        double best_gib_s = 0.0;
        for (int it = 0; it < 5; it++) {
            auto t0 = std::chrono::steady_clock::now();
            ctx.run_sync(p_verify, {&big, &out}, &pc, sizeof(pc), ng);
            auto t1 = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(t1 - t0).count();
            double gib_s = ((double)bw_bytes / (1024.0 * 1024.0 * 1024.0)) / dt;
            if (gib_s > best_gib_s) best_gib_s = gib_s;
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1)
            << "1 GiB VkBuffer streaming read best=" << best_gib_s << " GiB/s (Spark ref: 222.0 GiB/s)";
        gate.record("02_gpu_memory_bandwidth", best_gib_s > 50.0, oss.str());

        ctx.free_buffer(out);
        ctx.free_buffer(big);
    }

    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // -------------------------------------------------------------------------
    // Check 3: MXFP4 GEMV (official checkpoint split layout, ncol=1 & ncol=6 + real expert timing)
    // -------------------------------------------------------------------------
    {
        const uint32_t rows = 256, k = 512, ncol = 6;
        const uint32_t nblk = k / 32;
        std::vector<uint8_t> codes(rows * (k / 2));
        std::vector<uint8_t> scales(rows * nblk);
        std::vector<float> x(ncol * k);
        for (auto &c : codes) c = (uint8_t)(rng() & 0xffu);
        for (auto &s : scales) s = (uint8_t)(124 + (rng() % 7));  // 2^-3 .. 2^3
        for (auto &v : x) v = bf16r_cpu(dist(rng));

        // Exact CPU reference matching STBLarge butterfly tree + block order + bf16r
        std::vector<float> ref(ncol * rows, 0.0f);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t c = 0; c < ncol; c++) {
                float acc = 0.0f;
                for (uint32_t kb = 0; kb < nblk; kb++) {
                    float p[32];
                    const uint8_t *cb = &codes[(size_t)r * (k / 2) + kb * 16];
                    const float *xb = &x[(size_t)c * k + kb * 32];
                    for (int j = 0; j < 16; j++) {
                        p[2 * j + 0] = xb[2 * j + 0] * kFp4[cb[j] & 15u];
                        p[2 * j + 1] = xb[2 * j + 1] * kFp4[cb[j] >> 4u];
                    }
                    for (int o = 16; o > 0; o >>= 1)
                        for (int i = 0; i < o; i++) p[i] = p[i] + p[i + o];
                    acc += p[0] * e8m0_cpu(scales[(size_t)r * nblk + kb]);
                }
                ref[c * rows + r] = bf16r_cpu(acc);
            }
        }

        VkBuf bw = ctx.alloc_buffer(codes.size());
        VkBuf bs = ctx.alloc_buffer(scales.size());
        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf by = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bw.mapped, codes.data(), codes.size());
        std::memcpy(bs.mapped, scales.data(), scales.size());
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        ctx.flush(bw); ctx.flush(bs); ctx.flush(bx);

        struct { uint32_t rows, k, ncol, round_out; } pc = {rows, k, ncol, 1u};
        ctx.run_sync(p_mxfp4, {&bw, &bs, &bx, &by}, &pc, sizeof(pc), div_up(rows, 8));
        ctx.invalidate(by);

        DiffStats ds = compare_arrays((const float *)by.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "shape=[" << rows << "," << k << "] ncol=" << ncol
            << " maxAbs=" << ds.max_abs << " maxRel=" << ds.max_rel
            << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("03a_gemv_mxfp4_accuracy", ds.max_rel <= 1e-4f, oss.str());
        ctx.free_buffer(bw); ctx.free_buffer(bs); ctx.free_buffer(bx); ctx.free_buffer(by);

        // Real DeepSeek-V4.1 expert projection timing: w1 [2304, 5120] for ncol=1 and ncol=6
        const uint32_t erows = 2304, ek = 5120, enblk = ek / 32;
        VkBuf ew = ctx.alloc_buffer((size_t)erows * (ek / 2));
        VkBuf es = ctx.alloc_buffer((size_t)erows * enblk);
        VkBuf ex = ctx.alloc_buffer((size_t)6 * ek * 4);
        VkBuf ey = ctx.alloc_buffer((size_t)6 * erows * 4);
        std::memset(ew.mapped, 0x35, ew.size);
        std::memset(es.mapped, 127, es.size);
        std::memset(ex.mapped, 0, ex.size);
        ctx.flush(ew); ctx.flush(es); ctx.flush(ex);

        auto bench_mx = [&](uint32_t nc) {
            struct { uint32_t rows, k, ncol, round_out; } bpc = {erows, ek, nc, 1u};
            ctx.run_sync(p_mxfp4, {&ew, &es, &ex, &ey}, &bpc, sizeof(bpc), div_up(erows, 8));
            const int iters = 20;
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_cmd();
            for (int it = 0; it < iters; it++) {
                ctx.dispatch(p_mxfp4, {&ew, &es, &ex, &ey}, &bpc, sizeof(bpc), div_up(erows, 8));
            }
            ctx.end_and_wait();
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            double bytes = (double)(erows * (ek / 2) + erows * enblk);
            double gib_s = (bytes / (1024.0 * 1024.0 * 1024.0)) / (us * 1e-6);
            return std::make_pair(us, gib_s);
        };
        auto [us1, bw1] = bench_mx(1);
        auto [us6, bw6] = bench_mx(6);
        std::ostringstream toss;
        toss << std::fixed << std::setprecision(1)
             << "real expert [2304x5120] ncol=1: " << us1 << " us (" << bw1 << " GiB/s eff) | "
             << "ncol=6 (DSpark verify): " << us6 << " us (" << bw6 << " GiB/s eff, "
             << std::setprecision(2) << (us6 / (us1 > 0 ? us1 : 1.0)) << "x time for 6x tokens)";
        gate.record("03b_gemv_mxfp4_real_expert_bench", us1 > 0 && us6 > 0, toss.str());
        ctx.free_buffer(ew); ctx.free_buffer(es); ctx.free_buffer(ex); ctx.free_buffer(ey);
    }

    // -------------------------------------------------------------------------
    // Check 4: FP8 E4M3 + [32,32] UE8M0 GEMV
    // -------------------------------------------------------------------------
    {
        const uint32_t rows = 256, k = 512, ncol = 4;
        const uint32_t nblk = k / 32;
        std::vector<uint8_t> wf(rows * k);
        std::vector<uint8_t> scales((rows / 32) * nblk);
        std::vector<float> x(ncol * k);
        for (auto &b : wf) {
            uint8_t v = (uint8_t)(rng() & 0xffu);
            if ((v & 0x7fu) == 0x7fu) v = 0x38u;  // avoid NaN codes
            b = v;
        }
        for (auto &s : scales) s = (uint8_t)(124 + (rng() % 7));
        for (auto &v : x) v = bf16r_cpu(dist(rng));

        std::vector<float> ref(ncol * rows, 0.0f);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t c = 0; c < ncol; c++) {
                float acc = 0.0f;
                for (uint32_t kb = 0; kb < nblk; kb++) {
                    float p[32];
                    const uint8_t *wb = &wf[(size_t)r * k + kb * 32];
                    const float *xb = &x[(size_t)c * k + kb * 32];
                    for (int j = 0; j < 32; j++) p[j] = xb[j] * e4m3_cpu(wb[j]);
                    for (int o = 16; o > 0; o >>= 1)
                        for (int i = 0; i < o; i++) p[i] = p[i] + p[i + o];
                    acc += p[0] * e8m0_cpu(scales[(size_t)(r / 32) * nblk + kb]);
                }
                ref[c * rows + r] = bf16r_cpu(acc);
            }
        }

        VkBuf bw = ctx.alloc_buffer(wf.size());
        VkBuf bs = ctx.alloc_buffer(scales.size());
        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf by = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bw.mapped, wf.data(), wf.size());
        std::memcpy(bs.mapped, scales.data(), scales.size());
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        ctx.flush(bw); ctx.flush(bs); ctx.flush(bx);

        struct { uint32_t rows, k, ncol, round_out, group_rows, x_stride; } pc = {rows, k, ncol, 1u, 0u, 0u};
        ctx.run_sync(p_fp8, {&bw, &bs, &bx, &by}, &pc, sizeof(pc), div_up(rows, 8));
        ctx.invalidate(by);

        DiffStats ds = compare_arrays((const float *)by.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "shape=[" << rows << "," << k << "] ncol=" << ncol
            << " maxAbs=" << ds.max_abs << " maxRel=" << ds.max_rel
            << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("04_gemv_fp8_block32_accuracy", ds.max_rel <= 1e-4f, oss.str());
        ctx.free_buffer(bw); ctx.free_buffer(bs); ctx.free_buffer(bx); ctx.free_buffer(by);
    }

    // -------------------------------------------------------------------------
    // Check 5: BF16 GEMV
    // -------------------------------------------------------------------------
    {
        const uint32_t rows = 256, k = 512, ncol = 4;
        std::vector<uint16_t> w16(rows * k);
        std::vector<float> x(ncol * k);
        for (auto &h : w16) h = f32_to_bf16_bits(dist(rng));
        for (auto &v : x) v = bf16r_cpu(dist(rng));

        std::vector<float> ref(ncol * rows, 0.0f);
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t c = 0; c < ncol; c++) {
                float acc = 0.0f;
                for (uint32_t i = 0; i < k; i++) {
                    acc += x[c * k + i] * bf16_bits_to_f32(w16[r * k + i]);
                }
                ref[c * rows + r] = acc;
            }
        }

        VkBuf bw = ctx.alloc_buffer(w16.size() * 2);
        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf by = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bw.mapped, w16.data(), w16.size() * 2);
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        ctx.flush(bw); ctx.flush(bx);

        struct { uint32_t rows, k, ncol, round_out; } pc = {rows, k, ncol, 0u};
        ctx.run_sync(p_bf16, {&bw, &bx, &by}, &pc, sizeof(pc), div_up(rows, 8));
        ctx.invalidate(by);

        DiffStats ds = compare_arrays((const float *)by.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "shape=[" << rows << "," << k << "] ncol=" << ncol
            << " maxAbs=" << ds.max_abs << " maxRel=" << ds.max_rel;
        gate.record("05_gemv_bf16_accuracy", ds.max_rel <= 1e-4f, oss.str());
        ctx.free_buffer(bw); ctx.free_buffer(bx); ctx.free_buffer(by);
    }

    // -------------------------------------------------------------------------
    // Check 6: Dynamic FP8 Activation Quantization (per-32 UE8M0)
    // -------------------------------------------------------------------------
    {
        const uint32_t n = 4096, nblk = n / 32;
        std::vector<float> src(n), ref(n);
        for (uint32_t i = 0; i < n; i++) src[i] = dist(rng) * ((i % 97 == 0) ? 300.0f : 1.0f);
        src[0] = 0.0f; src[1] = 1e-7f; src[2] = -500.0f; src[3] = 500.0f;

        for (uint32_t b = 0; b < nblk; b++) {
            float amax = 1e-4f;
            for (uint32_t l = 0; l < 32; l++) amax = std::max(amax, std::fabs(src[b * 32 + l]));
            float s = pow2_ceil_cpu(amax * (1.0f / 448.0f));
            for (uint32_t l = 0; l < 32; l++) {
                float cl = std::min(std::max(src[b * 32 + l] / s, -448.0f), 448.0f);
                ref[b * 32 + l] = bf16r_cpu(e4m3_round_cpu(cl) * s);
            }
        }

        VkBuf bs = ctx.alloc_buffer(n * 4);
        VkBuf bd = ctx.alloc_buffer(n * 4);
        std::memcpy(bs.mapped, src.data(), n * 4);
        ctx.flush(bs);
        ctx.run_sync(p_actq, {&bs, &bd}, &nblk, sizeof(nblk), div_up(nblk, 8));
        ctx.invalidate(bd);

        DiffStats ds = compare_arrays((const float *)bd.mapped, ref.data(), n);
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "n=" << n << " maxAbs=" << ds.max_abs
            << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("06_act_quant_fp8_ue8m0", ds.bit_exact == ds.total, oss.str());
        ctx.free_buffer(bs); ctx.free_buffer(bd);
    }

    // -------------------------------------------------------------------------
    // Check 7: RMSNorm (eps = 1e-20, dim = 5120)
    // -------------------------------------------------------------------------
    {
        const uint32_t rows = 4, dim = 5120;
        const float eps = 1e-20f;
        std::vector<float> x(rows * dim), w(dim), ref(rows * dim);
        for (auto &v : x) v = dist(rng);
        for (auto &v : w) v = 0.5f + 0.5f * std::fabs(dist(rng));

        for (uint32_t r = 0; r < rows; r++) {
            double ss = 0.0;
            for (uint32_t i = 0; i < dim; i++) ss += (double)x[r * dim + i] * (double)x[r * dim + i];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (uint32_t i = 0; i < dim; i++) ref[r * dim + i] = bf16r_cpu(w[i] * (x[r * dim + i] * inv));
        }

        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf bw = ctx.alloc_buffer(w.size() * 4);
        VkBuf bo = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        std::memcpy(bw.mapped, w.data(), w.size() * 4);
        ctx.flush(bx); ctx.flush(bw);

        struct { uint32_t rows, dim; float eps; } pc = {rows, dim, eps};
        ctx.run_sync(p_rms, {&bx, &bw, &bo}, &pc, sizeof(pc), rows);
        ctx.invalidate(bo);

        DiffStats ds = compare_arrays((const float *)bo.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "rows=" << rows << " dim=" << dim << " maxAbs=" << ds.max_abs
            << " maxRel=" << ds.max_rel << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("07_rms_norm_bf16", ds.max_rel <= 1e-2f && ds.bit_exact >= ds.total * 99 / 100, oss.str());
        ctx.free_buffer(bx); ctx.free_buffer(bw); ctx.free_buffer(bo);
    }

    // -------------------------------------------------------------------------
    // Check 8: Clamped SwiGLU (swiglu_limit = 10.0)
    // -------------------------------------------------------------------------
    {
        const uint32_t count = 6, n = 2304;
        const float limit = 10.0f;
        std::vector<float> g(count * n), u(count * n), w(count), ref(count * n);
        for (size_t i = 0; i < g.size(); i++) {
            g[i] = dist(rng) * 8.0f;  // includes > 10 and < -10
            u[i] = dist(rng) * 8.0f;
        }
        for (uint32_t s = 0; s < count; s++) w[s] = 0.25f * (s + 1);

        for (uint32_t s = 0; s < count; s++) {
            for (uint32_t i = 0; i < n; i++) {
                float gv = std::min(g[s * n + i], limit);
                float uv = std::min(std::max(u[s * n + i], -limit), limit);
                ref[s * n + i] = bf16r_cpu((gv / (1.0f + std::exp(-gv))) * uv * w[s]);
            }
        }

        VkBuf bg = ctx.alloc_buffer(g.size() * 4);
        VkBuf bu = ctx.alloc_buffer(u.size() * 4);
        VkBuf bw = ctx.alloc_buffer(w.size() * 4);
        VkBuf bo = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bg.mapped, g.data(), g.size() * 4);
        std::memcpy(bu.mapped, u.data(), u.size() * 4);
        std::memcpy(bw.mapped, w.data(), w.size() * 4);
        ctx.flush(bg); ctx.flush(bu); ctx.flush(bw);

        struct { uint32_t n, count; float limit; } pc = {n, count, limit};
        ctx.run_sync(p_swiglu, {&bg, &bu, &bw, &bo}, &pc, sizeof(pc), div_up(n, 256), count);
        ctx.invalidate(bo);

        DiffStats ds = compare_arrays((const float *)bo.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "count=" << count << " n=" << n << " maxAbs=" << ds.max_abs
            << " maxRel=" << ds.max_rel << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("08_swiglu_clamped_bf16", ds.max_rel <= 1e-2f && ds.bit_exact >= ds.total * 99 / 100, oss.str());
        ctx.free_buffer(bg); ctx.free_buffer(bu); ctx.free_buffer(bw); ctx.free_buffer(bo);
    }

    // -------------------------------------------------------------------------
    // Check 9: RoPE (forward + inverse)
    // -------------------------------------------------------------------------
    {
        const uint32_t npos = 4, heads = 8, width = 512, rope = 64, pos0 = 7;
        const uint32_t xstride = heads * width;
        std::vector<float> x(npos * xstride), ref(npos * xstride), cs((pos0 + npos) * rope);
        for (auto &v : x) v = bf16r_cpu(dist(rng));
        for (uint32_t p = 0; p < pos0 + npos; p++) {
            for (uint32_t j = 0; j < rope / 2; j++) {
                float ang = (float)p * std::pow(10000.0f, -2.0f * j / (float)rope);
                cs[p * rope + 2 * j + 0] = std::cos(ang);
                cs[p * rope + 2 * j + 1] = std::sin(ang);
            }
        }
        ref = x;
        for (uint32_t po = 0; po < npos; po++) {
            for (uint32_t h = 0; h < heads; h++) {
                for (uint32_t j = 0; j < rope / 2; j++) {
                    float c = cs[(pos0 + po) * rope + 2 * j + 0];
                    float s = cs[(pos0 + po) * rope + 2 * j + 1];
                    size_t idx = po * xstride + h * width + (width - rope) + 2 * j;
                    float a = ref[idx], b = ref[idx + 1];
                    ref[idx + 0] = bf16r_cpu(a * c - b * s);
                    ref[idx + 1] = bf16r_cpu(a * s + b * c);
                }
            }
        }

        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf bcs = ctx.alloc_buffer(cs.size() * 4);
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        std::memcpy(bcs.mapped, cs.data(), cs.size() * 4);
        ctx.flush(bx); ctx.flush(bcs);

        struct { uint32_t heads, width, rope, inverse, xstride, pos0; } pc = {
            heads, width, rope, 0u, xstride, pos0
        };
        ctx.run_sync(p_rope, {&bx, &bcs}, &pc, sizeof(pc), div_up(heads * (rope / 2), 256), npos);
        ctx.invalidate(bx);

        DiffStats ds = compare_arrays((const float *)bx.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "npos=" << npos << " heads=" << heads << " rope=" << rope
            << " maxAbs=" << ds.max_abs << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("09_rope_adjacent_bf16",
                    ds.max_abs <= 1e-5f && ds.bit_exact >= ds.total * 999 / 1000, oss.str());
        ctx.free_buffer(bx); ctx.free_buffer(bcs);
    }

    // -------------------------------------------------------------------------
    // Check 10: Router sqrt(softplus(logit))
    // -------------------------------------------------------------------------
    {
        const uint32_t n = 384;
        std::vector<float> in(n), ref(n);
        for (uint32_t i = 0; i < n; i++) {
            float v = -15.0f + 45.0f * ((float)i / (float)n);
            in[i] = v;
            ref[i] = std::sqrt(v > 20.0f ? v : std::log1p(std::exp(v)));
        }
        VkBuf bi = ctx.alloc_buffer(n * 4);
        VkBuf bo = ctx.alloc_buffer(n * 4);
        std::memcpy(bi.mapped, in.data(), n * 4);
        ctx.flush(bi);
        ctx.run_sync(p_router, {&bi, &bo}, &n, sizeof(n), div_up(n, 256));
        ctx.invalidate(bo);

        DiffStats ds = compare_arrays((const float *)bo.mapped, ref.data(), n);
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "n=" << n << " maxAbs=" << ds.max_abs << " maxRel=" << ds.max_rel;
        gate.record("10_router_sqrt_softplus", ds.max_rel <= 1e-5f, oss.str());
        ctx.free_buffer(bi); ctx.free_buffer(bo);
    }

    // -------------------------------------------------------------------------
    // Check 11: Hyper-Connection mHC Sinkhorn-Knopp (hc=4, dim=5120, 20 iters)
    // -------------------------------------------------------------------------
    {
        const uint32_t npos = 3, hc = 4, dim = 5120, iters = 20;
        const uint32_t n = hc * dim, mix = (2 + hc) * hc;  // 24
        const float norm_eps = 1e-20f, hc_eps = 1e-6f;
        std::vector<float> x(npos * n), fn(mix * n), scale = {0.1f, 0.2f, 0.15f}, base(mix);
        for (auto &v : x) v = dist(rng) * 0.5f;
        for (auto &v : fn) v = dist(rng) * 0.01f;
        for (auto &v : base) v = dist(rng) * 0.2f;

        std::vector<float> ref_pre(npos * hc), ref_post(npos * hc), ref_comb(npos * hc * hc);
        for (uint32_t p = 0; p < npos; p++) {
            double ss = 0.0;
            for (uint32_t i = 0; i < n; i++) ss += (double)x[p * n + i] * (double)x[p * n + i];
            float sq = 1.0f / std::sqrt((float)(ss / n) + norm_eps);
            std::vector<float> dots(mix, 0.0f);
            for (uint32_t m = 0; m < mix; m++) {
                double a = 0.0;
                for (uint32_t i = 0; i < n; i++) a += (double)fn[m * n + i] * (double)x[p * n + i];
                dots[m] = (float)a;
            }
            for (uint32_t l = 0; l < hc; l++) {
                ref_pre[p * hc + l] = 1.0f / (1.0f + std::exp(-(dots[l] * sq * scale[0] + base[l]))) + hc_eps;
                ref_post[p * hc + l] = 2.0f / (1.0f + std::exp(-(dots[l + hc] * sq * scale[1] + base[l + hc])));
            }
            float c[16];
            for (uint32_t i = 0; i < 16; i++) c[i] = dots[2 * hc + i] * sq * scale[2] + base[2 * hc + i];
            for (uint32_t j = 0; j < hc; j++) {
                float mx = -1e30f;
                for (uint32_t k = 0; k < hc; k++) mx = std::max(mx, c[j * hc + k]);
                float sum = 0.0f;
                for (uint32_t k = 0; k < hc; k++) { c[j * hc + k] = std::exp(c[j * hc + k] - mx); sum += c[j * hc + k]; }
                for (uint32_t k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / sum + hc_eps;
            }
            for (uint32_t it = 0; it < iters; it++) {
                if (it > 0) {
                    for (uint32_t j = 0; j < hc; j++) {
                        float sum = 0.0f;
                        for (uint32_t k = 0; k < hc; k++) sum += c[j * hc + k];
                        for (uint32_t k = 0; k < hc; k++) c[j * hc + k] /= (sum + hc_eps);
                    }
                }
                for (uint32_t k = 0; k < hc; k++) {
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < hc; j++) sum += c[j * hc + k];
                    for (uint32_t j = 0; j < hc; j++) c[j * hc + k] /= (sum + hc_eps);
                }
            }
            for (uint32_t i = 0; i < 16; i++) ref_comb[p * 16 + i] = c[i];
        }

        VkBuf bx = ctx.alloc_buffer(x.size() * 4);
        VkBuf bfn = ctx.alloc_buffer(fn.size() * 4);
        VkBuf bsc = ctx.alloc_buffer(scale.size() * 4);
        VkBuf bba = ctx.alloc_buffer(base.size() * 4);
        VkBuf bpre = ctx.alloc_buffer(ref_pre.size() * 4);
        VkBuf bpost = ctx.alloc_buffer(ref_post.size() * 4);
        VkBuf bcomb = ctx.alloc_buffer(ref_comb.size() * 4);
        std::memcpy(bx.mapped, x.data(), x.size() * 4);
        std::memcpy(bfn.mapped, fn.data(), fn.size() * 4);
        std::memcpy(bsc.mapped, scale.data(), scale.size() * 4);
        std::memcpy(bba.mapped, base.data(), base.size() * 4);
        ctx.flush(bx); ctx.flush(bfn); ctx.flush(bsc); ctx.flush(bba);

        struct { uint32_t hc, dim, iters; float norm_eps, hc_eps; } pc = {
            hc, dim, iters, norm_eps, hc_eps
        };
        ctx.run_sync(p_hc, {&bx, &bfn, &bsc, &bba, &bpre, &bpost, &bcomb}, &pc, sizeof(pc), npos);
        ctx.invalidate(bpre); ctx.invalidate(bpost); ctx.invalidate(bcomb);

        auto dp = compare_arrays((const float *)bpre.mapped, ref_pre.data(), ref_pre.size());
        auto dq = compare_arrays((const float *)bpost.mapped, ref_post.data(), ref_post.size());
        auto dc = compare_arrays((const float *)bcomb.mapped, ref_comb.data(), ref_comb.size());
        float worst = std::max({dp.max_abs, dq.max_abs, dc.max_abs});
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "npos=" << npos << " hc=4 dim=5120 iters=20 preMaxAbs=" << dp.max_abs
            << " postMaxAbs=" << dq.max_abs << " combMaxAbs=" << dc.max_abs;
        gate.record("11_hc_sinkhorn_mhc", worst <= 1e-5f, oss.str());
        ctx.free_buffer(bx); ctx.free_buffer(bfn); ctx.free_buffer(bsc); ctx.free_buffer(bba);
        ctx.free_buffer(bpre); ctx.free_buffer(bpost); ctx.free_buffer(bcomb);
    }

    // -------------------------------------------------------------------------
    // Check 12: Engram SSD row dequant + Engram gate
    // -------------------------------------------------------------------------
    {
        const uint32_t n_rows = 8;
        std::vector<uint8_t> raw(n_rows * 264);
        for (uint32_t r = 0; r < n_rows; r++) {
            for (uint32_t c = 0; c < 256; c++) {
                uint8_t v = (uint8_t)(rng() & 0xffu);
                if ((v & 0x7fu) == 0x7fu) v = 0x38u;
                raw[r * 264 + c] = v;
            }
            for (uint32_t s = 0; s < 8; s++) raw[r * 264 + 256 + s] = (uint8_t)(124 + (rng() % 6));
        }
        std::vector<float> ref_rows(n_rows * 256);
        for (uint32_t r = 0; r < n_rows; r++) {
            for (uint32_t c = 0; c < 256; c++) {
                ref_rows[r * 256 + c] = bf16r_cpu(e4m3_cpu(raw[r * 264 + c]) * e8m0_cpu(raw[r * 264 + 256 + c / 32]));
            }
        }
        VkBuf braw = ctx.alloc_buffer(raw.size());
        VkBuf bro = ctx.alloc_buffer(ref_rows.size() * 4);
        std::memcpy(braw.mapped, raw.data(), raw.size());
        ctx.flush(braw);
        ctx.run_sync(p_erows, {&braw, &bro}, &n_rows, sizeof(n_rows), div_up(n_rows * 256, 256));
        ctx.invalidate(bro);
        auto dr = compare_arrays((const float *)bro.mapped, ref_rows.data(), ref_rows.size());
        ctx.free_buffer(braw); ctx.free_buffer(bro);

        // Engram gate
        const uint32_t dim = 5120, hc = 4;
        const float eps = 1e-20f;
        std::vector<float> h(hc * dim), kv((hc + 1) * dim), qw(hc * dim), kw(hc * dim);
        for (auto &v : h) v = bf16r_cpu(dist(rng));
        for (auto &v : kv) v = bf16r_cpu(dist(rng));
        for (auto &v : qw) v = dist(rng) * 0.5f;
        for (auto &v : kw) v = dist(rng) * 0.5f;
        std::vector<float> ref_h = h;
        const float inv_sqd = (float)(1.0 / std::sqrt((double)dim));
        for (uint32_t j = 0; j < hc; j++) {
            double hh = 0.0, kk = 0.0, dt = 0.0;
            for (uint32_t i = 0; i < dim; i++) {
                float hj = ref_h[j * dim + i], ky = kv[j * dim + i];
                float w = qw[j * dim + i] * kw[j * dim + i];
                hh += (double)hj * hj;
                kk += (double)ky * ky;
                dt += (double)hj * w * ky;
            }
            float rstd = (1.0f / std::sqrt((float)(hh / dim) + eps)) * (1.0f / std::sqrt((float)(kk / dim) + eps));
            float d = (float)dt * rstd * inv_sqd;
            float gt = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(d), 1e-6f)), d)));
            for (uint32_t i = 0; i < dim; i++) ref_h[j * dim + i] = bf16r_cpu(ref_h[j * dim + i] + gt * kv[hc * dim + i]);
        }

        VkBuf bh = ctx.alloc_buffer(h.size() * 4);
        VkBuf bkv = ctx.alloc_buffer(kv.size() * 4);
        VkBuf bqw = ctx.alloc_buffer(qw.size() * 4);
        VkBuf bkw = ctx.alloc_buffer(kw.size() * 4);
        std::memcpy(bh.mapped, h.data(), h.size() * 4);
        std::memcpy(bkv.mapped, kv.data(), kv.size() * 4);
        std::memcpy(bqw.mapped, qw.data(), qw.size() * 4);
        std::memcpy(bkw.mapped, kw.data(), kw.size() * 4);
        ctx.flush(bh); ctx.flush(bkv); ctx.flush(bqw); ctx.flush(bkw);

        struct { uint32_t dim, hc; float eps, inv_sqrt_dim; } pc = {dim, hc, eps, inv_sqd};
        ctx.run_sync(p_egate, {&bh, &bkv, &bqw, &bkw}, &pc, sizeof(pc), hc);
        ctx.invalidate(bh);
        auto dg = compare_arrays((const float *)bh.mapped, ref_h.data(), ref_h.size());

        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "rowsBitExact=" << dr.bit_exact << "/" << dr.total
            << " gateMaxAbs=" << dg.max_abs << " gateBitExact=" << dg.bit_exact << "/" << dg.total;
        gate.record("12_engram_rows_and_gate", dr.bit_exact == dr.total && dg.max_rel <= 1e-2f, oss.str());
        ctx.free_buffer(bh); ctx.free_buffer(bkv); ctx.free_buffer(bqw); ctx.free_buffer(bkw);
    }

    // -------------------------------------------------------------------------
    // Check 13: DSA Indexer Score + Exact 4-Pass Radix Top-K (with ties & negatives!)
    // -------------------------------------------------------------------------
    {
        const uint32_t n = 2048, heads = 32, d = 128, k = 512;
        const int offset = 128;
        std::vector<float> q(heads * d), keys(n * d), w(heads), ref_s(n);
        for (auto &v : q) v = bf16r_cpu(dist(rng) * 0.5f);
        for (auto &v : keys) v = bf16r_cpu(dist(rng) * 0.5f);
        for (auto &v : w) v = 0.5f + 0.5f * std::fabs(dist(rng));

        for (uint32_t t = 0; t < n; t++) {
            float acc = 0.0f;
            for (uint32_t h = 0; h < heads; h++) {
                float a = 0.0f;
                for (uint32_t i = 0; i < d; i++) a += q[h * d + i] * keys[t * d + i];
                a = bf16r_cpu(a);
                acc += bf16r_cpu(std::max(a, 0.0f) * w[h]);
            }
            ref_s[t] = bf16r_cpu(acc);
        }

        VkBuf bq = ctx.alloc_buffer(q.size() * 4);
        VkBuf bk = ctx.alloc_buffer(keys.size() * 4);
        VkBuf bw = ctx.alloc_buffer(w.size() * 4);
        VkBuf bs = ctx.alloc_buffer(n * 4);
        std::memcpy(bq.mapped, q.data(), q.size() * 4);
        std::memcpy(bk.mapped, keys.data(), keys.size() * 4);
        std::memcpy(bw.mapped, w.data(), w.size() * 4);
        ctx.flush(bq); ctx.flush(bk); ctx.flush(bw);

        struct { uint32_t n, heads, d; } spc = {n, heads, d};
        ctx.run_sync(p_idx_sc, {&bq, &bk, &bw, &bs}, &spc, sizeof(spc), div_up(n, 8));
        ctx.invalidate(bs);
        auto dsc = compare_arrays((const float *)bs.mapped, ref_s.data(), n);

        // Now inject explicit ties, negative scores, and -inf into a separate score vector to stress radix top-k
        std::vector<float> tk_scores(n);
        for (uint32_t i = 0; i < n; i++) {
            if (i % 7 == 0) tk_scores[i] = 3.5f;   // many ties right around threshold
            else if (i % 19 == 0) tk_scores[i] = -std::numeric_limits<float>::infinity();
            else tk_scores[i] = dist(rng) * 4.0f;
        }
        // CPU reference: top k by fkey descending, tie-break lowest index first, output ascending index order
        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            uint32_t ka = fkey_cpu(tk_scores[a]), kb = fkey_cpu(tk_scores[b]);
            if (ka != kb) return ka > kb;
            return a < b;
        });
        std::vector<int> ref_picks(k);
        for (uint32_t i = 0; i < k; i++) ref_picks[i] = offset + (int)order[i];
        std::sort(ref_picks.begin(), ref_picks.end());

        VkBuf btks = ctx.alloc_buffer(n * 4);
        VkBuf bpicks = ctx.alloc_buffer(k * sizeof(int));
        std::memcpy(btks.mapped, tk_scores.data(), n * 4);
        ctx.flush(btks);
        struct { uint32_t n, k; int offset; } tpc = {n, k, offset};
        ctx.run_sync(p_idx_tk, {&btks, &bpicks}, &tpc, sizeof(tpc), 1);
        ctx.invalidate(bpicks);

        const int *got_picks = (const int *)bpicks.mapped;
        // Wait: STBLarge k_index_topk places larger keys first then equal keys in ascending order;
        // verify exact set equality + exact tie-breaking + exact count!
        std::vector<int> got_sorted(got_picks, got_picks + k);
        std::sort(got_sorted.begin(), got_sorted.end());
        size_t exact_matches = 0;
        for (uint32_t i = 0; i < k; i++) {
            if (got_sorted[i] == ref_picks[i]) exact_matches++;
        }

        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "indexScoreMaxRel=" << dsc.max_rel
            << " scoreBitExact=" << dsc.bit_exact << "/" << dsc.total
            << " radixTopK(2048->512 w/ties)=" << exact_matches << "/" << k;
        gate.record("13_dsa_index_score_and_radix_topk",
                    dsc.max_rel <= 1e-2f && exact_matches == k, oss.str());

        ctx.free_buffer(bq); ctx.free_buffer(bk); ctx.free_buffer(bw); ctx.free_buffer(bs);
        ctx.free_buffer(btks); ctx.free_buffer(bpicks);
    }

    // -------------------------------------------------------------------------
    // Check 14: DSA Sparse MQA Attention (heads=64, d=512, window+sparse+sink)
    // -------------------------------------------------------------------------
    {
        const uint32_t heads = 64, d = 512, n1 = 128, n2 = 256, n_idx = 256;
        const float scale = 1.0f / std::sqrt((float)d);
        std::vector<float> q(heads * d), kv1(n1 * d), kv2(n2 * d), sink(heads);
        std::vector<int> idx(n_idx);
        for (auto &v : q) v = bf16r_cpu(dist(rng) * 0.5f);
        for (auto &v : kv1) v = bf16r_cpu(dist(rng) * 0.5f);
        for (auto &v : kv2) v = bf16r_cpu(dist(rng) * 0.5f);
        for (auto &v : sink) v = dist(rng) * 0.5f;
        for (uint32_t t = 0; t < n_idx; t++) {
            if (t < n1) idx[t] = (int)t;
            else if (t == n_idx - 1) idx[t] = -1;  // masked slot test
            else idx[t] = (int)(n1 + ((t - n1) * 2) % n2);
        }

        std::vector<float> ref(heads * d, 0.0f);
        for (uint32_t h = 0; h < heads; h++) {
            std::vector<float> sc(n_idx, -1e30f);
            float mx = -1e30f;
            for (uint32_t t = 0; t < n_idx; t++) {
                int r = idx[t];
                if (r < 0) continue;
                const float *kv = (r < (int)n1) ? &kv1[(size_t)r * d] : &kv2[(size_t)(r - (int)n1) * d];
                float a = 0.0f;
                for (uint32_t i = 0; i < d; i++) a += q[h * d + i] * kv[i];
                sc[t] = a * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            std::vector<float> pr(n_idx, 0.0f);
            float denom = std::exp(sink[h] - mx);
            for (uint32_t t = 0; t < n_idx; t++) {
                if (idx[t] < 0) continue;
                float e = std::exp(sc[t] - mx);
                pr[t] = bf16r_cpu(e);
                denom += e;
            }
            for (uint32_t i = 0; i < d; i++) {
                float a = 0.0f;
                for (uint32_t t = 0; t < n_idx; t++) {
                    int r = idx[t];
                    if (r < 0) continue;
                    const float *kv = (r < (int)n1) ? &kv1[(size_t)r * d] : &kv2[(size_t)(r - (int)n1) * d];
                    a += pr[t] * kv[i];
                }
                ref[h * d + i] = bf16r_cpu(a / denom);
            }
        }

        VkBuf bq = ctx.alloc_buffer(q.size() * 4);
        VkBuf bk1 = ctx.alloc_buffer(kv1.size() * 4);
        VkBuf bk2 = ctx.alloc_buffer(kv2.size() * 4);
        VkBuf bidx = ctx.alloc_buffer(idx.size() * 4);
        VkBuf bsink = ctx.alloc_buffer(sink.size() * 4);
        VkBuf bout = ctx.alloc_buffer(ref.size() * 4);
        std::memcpy(bq.mapped, q.data(), q.size() * 4);
        std::memcpy(bk1.mapped, kv1.data(), kv1.size() * 4);
        std::memcpy(bk2.mapped, kv2.data(), kv2.size() * 4);
        std::memcpy(bidx.mapped, idx.data(), idx.size() * 4);
        std::memcpy(bsink.mapped, sink.data(), sink.size() * 4);
        ctx.flush(bq); ctx.flush(bk1); ctx.flush(bk2); ctx.flush(bidx); ctx.flush(bsink);

        struct { uint32_t heads, d, n1, n_idx; float scale; } pc = {heads, d, n1, n_idx, scale};
        ctx.run_sync(p_dsa_att, {&bq, &bk1, &bk2, &bidx, &bsink, &bout}, &pc, sizeof(pc), heads);
        ctx.invalidate(bout);

        DiffStats ds = compare_arrays((const float *)bout.mapped, ref.data(), ref.size());
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "heads=" << heads << " d=" << d << " n_idx=" << n_idx
            << " maxAbs=" << ds.max_abs << " maxRel=" << ds.max_rel
            << " bitExact=" << ds.bit_exact << "/" << ds.total;
        gate.record("14_dsa_sparse_attn_accuracy",
                    ds.max_abs <= 1e-2f && ds.bit_exact >= ds.total * 99 / 100, oss.str());
        ctx.free_buffer(bq); ctx.free_buffer(bk1); ctx.free_buffer(bk2);
        ctx.free_buffer(bidx); ctx.free_buffer(bsink); ctx.free_buffer(bout);
    }

    // -------------------------------------------------------------------------
    // Check 15: Hardware BF16 Cooperative Matrix GEMM (8x8x8 Borealis simdgroup)
    // -------------------------------------------------------------------------
    {
        if (!ctx.has_bf16_coopmat()) {
            gate.record("15_gemm_bf16_coopmat", false, "Device does not advertise shaderBFloat16CooperativeMatrix");
        } else {
            const uint32_t M = 128, N = 512, K = 512;
            std::vector<uint16_t> A(M * K), B(N * K);  // B is [N, K] row-major (b_trans=1)
            for (auto &h : A) h = f32_to_bf16_bits(dist(rng) * 0.5f);
            for (auto &h : B) h = f32_to_bf16_bits(dist(rng) * 0.5f);

            std::vector<float> ref(M * N, 0.0f);
            for (uint32_t m = 0; m < M; m++) {
                for (uint32_t n = 0; n < N; n++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; k++) {
                        acc += bf16_bits_to_f32(A[m * K + k]) * bf16_bits_to_f32(B[n * K + k]);
                    }
                    ref[m * N + n] = acc;
                }
            }

            VkBuf bA = ctx.alloc_buffer(A.size() * 2);
            VkBuf bB = ctx.alloc_buffer(B.size() * 2);
            VkBuf bC = ctx.alloc_buffer(ref.size() * 4);
            std::memcpy(bA.mapped, A.data(), A.size() * 2);
            std::memcpy(bB.mapped, B.data(), B.size() * 2);
            ctx.flush(bA); ctx.flush(bB);

            struct { uint32_t M, N, K, b_trans; } pc = {M, N, K, 1u};
            ctx.run_sync(p_bf16_cm, {&bA, &bB, &bC}, &pc, sizeof(pc), div_up(N, 16), div_up(M, 16));
            ctx.invalidate(bC);

            DiffStats ds = compare_arrays((const float *)bC.mapped, ref.data(), ref.size());

            // Throughput microbench on [256, 2048, 2048]
            const uint32_t bM = 256, bN = 2048, bK = 2048;
            VkBuf tA = ctx.alloc_buffer((size_t)bM * bK * 2);
            VkBuf tB = ctx.alloc_buffer((size_t)bN * bK * 2);
            VkBuf tC = ctx.alloc_buffer((size_t)bM * bN * 4);
            struct { uint32_t M, N, K, b_trans; } bpc = {bM, bN, bK, 1u};
            ctx.run_sync(p_bf16_cm, {&tA, &tB, &tC}, &bpc, sizeof(bpc), div_up(bN, 16), div_up(bM, 16));
            const int iters = 10;
            auto t0 = std::chrono::steady_clock::now();
            ctx.begin_cmd();
            for (int it = 0; it < iters; it++) {
                ctx.dispatch(p_bf16_cm, {&tA, &tB, &tC}, &bpc, sizeof(bpc), div_up(bN, 16), div_up(bM, 16));
            }
            ctx.end_and_wait();
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
            double tflops = (2.0 * (double)bM * bN * bK) / (sec * 1e12);

            std::ostringstream oss;
            oss << std::scientific << std::setprecision(2)
                << "8x8x8 coopmat [128x512x512] maxAbs=" << ds.max_abs
                << " maxRel=" << ds.max_rel
                << std::fixed << std::setprecision(2)
                << " | [256x2048x2048] " << (sec * 1e3) << " ms (" << tflops << " TFLOPS)";
            gate.record("15_gemm_bf16_coopmat", ds.max_rel <= 1e-4f, oss.str());
            ctx.free_buffer(bA); ctx.free_buffer(bB); ctx.free_buffer(bC);
            ctx.free_buffer(tA); ctx.free_buffer(tB); ctx.free_buffer(tC);
        }
    }

    // -------------------------------------------------------------------------
    // Check 16: Real post-resident sharded (< 4 GiB) VkExpertPool + cross-bank O_DIRECT + MXFP4
    // -------------------------------------------------------------------------
    {
        // Step 1: Actually allocate resident buffers FIRST, then query live remaining budget
        const size_t real_res_bytes = 256ULL * 1024 * 1024;  // 256 MiB synthetic resident block
        VkBuf res_buf = ctx.alloc_buffer(real_res_bytes, false);
        std::memset(res_buf.mapped, 0x11, 4096);
        const HeapBudget hb_after_res = ctx.query_budget();

        // Step 2: Allocate sharded VkExpertPool with 40 MiB max_bank_bytes (< 4 GiB) and 17.93 MiB slots -> 3 banks!
        const uint32_t rows = 2304, k = 5120, nblk = k / 32;
        const size_t w_bytes = (size_t)rows * (k / 2);     // 5,898,240 B
        const size_t s_bytes = (size_t)rows * nblk;        //   368,640 B
        const size_t mat_stride = ((w_bytes + s_bytes + 4095) / 4096) * 4096;
        const size_t slot_payload = 3 * mat_stride;        // ~18 MiB per expert
        VkExpertPool pool;
        pool.init(ctx, slot_payload, 4ULL * 1024 * 1024 * 1024, 5, 40ULL * 1024 * 1024, true);

        // Verify every bank is strictly < maxStorageBufferRange AND multi-bank sharding happened (slot 4 in bank >= 2)
        bool banks_under_limit = pool.num_banks() >= 2;
        for (size_t b = 0; b < pool.num_banks(); b++) {
            if (pool.bank_bytes(b) >= ctx.max_storage_range()) banks_under_limit = false;
        }

        // Write a real MXFP4 matrix file, drop page cache, io_uring O_DIRECT into slot 3 (bank 1, non-zero offset!)
        const size_t target_slot = 3;
        ExpertSlotRef sref = pool.slot(target_slot);
        std::vector<uint8_t> file_buf(mat_stride, 0);
        for (size_t i = 0; i < w_bytes; i++) file_buf[i] = (uint8_t)((i * 37 + 13) & 0xffu);
        for (size_t i = 0; i < s_bytes; i++) file_buf[w_bytes + i] = (uint8_t)(124 + (i % 6));
        ScopedTempFile etmp(probe_dir, "vk_bank_expert_");
        {
            const uint8_t *p = file_buf.data();
            size_t rem = file_buf.size();
            while (rem > 0) {
                ssize_t n = ::write(etmp.fd, p, rem);
                if (n <= 0) throw std::runtime_error("write failed on bank expert probe file");
                p += n; rem -= (size_t)n;
            }
            ::fsync(etmp.fd);
            ::posix_fadvise(etmp.fd, 0, (off_t)file_buf.size(), POSIX_FADV_DONTNEED);
            etmp.close_fd();
        }

        // Load straight into bank[sref.bank_idx] at sref.byte_offset + mat_stride (2nd matrix inside slot!)
        DirectReadResult dr = uring_read_into_mapped(etmp.path, 0, sref.host_ptr + mat_stride, mat_stride, 2 * 1024 * 1024, 16);

        // Run gemv_mxfp4 directly via VkBufSlice binding inside that sharded bank!
        std::vector<float> x(k);
        for (uint32_t i = 0; i < k; i++) x[i] = bf16r_cpu(dist(rng) * 0.25f);
        VkBuf bx = ctx.alloc_buffer(k * 4);
        VkBuf by = ctx.alloc_buffer(rows * 4);
        std::memcpy(bx.mapped, x.data(), k * 4);
        ctx.flush(bx);

        VkBufSlice sl_w = pool.subslice(target_slot, mat_stride, w_bytes);
        VkBufSlice sl_s = pool.subslice(target_slot, mat_stride + w_bytes, s_bytes);
        struct { uint32_t rows, k, ncol, round_out; } pc = {rows, k, 1u, 1u};
        ctx.run_sync_slices(p_mxfp4, {sl_w, sl_s, {&bx, 0, VK_WHOLE_SIZE}, {&by, 0, VK_WHOLE_SIZE}},
                            &pc, sizeof(pc), div_up(rows, 8));
        ctx.invalidate(by);

        // Verify first 64 output rows against CPU reference
        size_t exact = 0;
        float max_rel = 0.0f;
        const float *got = (const float *)by.mapped;
        for (uint32_t r = 0; r < 64; r++) {
            float acc = 0.0f;
            for (uint32_t kb = 0; kb < nblk; kb++) {
                float bsum = 0.0f;
                const uint8_t *cb = &file_buf[(size_t)r * (k / 2) + kb * 16];
                for (int j = 0; j < 16; j++) {
                    bsum += x[kb * 32 + 2 * j + 0] * kFp4[cb[j] & 15u] +
                            x[kb * 32 + 2 * j + 1] * kFp4[cb[j] >> 4u];
                }
                acc += bsum * e8m0_cpu(file_buf[w_bytes + (size_t)r * nblk + kb]);
            }
            float rf = bf16r_cpu(acc);
            if (f32_bits(got[r]) == f32_bits(rf)) exact++;
            float rd = std::fabs(got[r] - rf) / std::max(1e-6f, std::fabs(rf));
            if (rd > max_rel) max_rel = rd;
        }

        // Also report real production bank count for 3.5 GiB banks after actual resident usage
        const size_t prod_slots_per_bank = ((size_t)3584 * 1024 * 1024) / pool.slot_stride();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "afterRealRes(" << (hb_after_res.heap_usage / (1024.0 * 1024.0)) << " MiB used) "
            << "testBanks=" << pool.num_banks() << " (slot=" << target_slot << " in bank=" << sref.bank_idx
            << " off=" << (sref.byte_offset / (1024 * 1024)) << "MiB) "
            << "ioMode=" << (dr.mode == DirectReadMode::DirectIntoMapped ? "DIRECT_ZERO_COPY" : "STAGED")
            << " gemvExact=" << exact << "/64 maxRel=" << std::scientific << max_rel
            << " | prod3.5GiBBankCap=" << prod_slots_per_bank << " experts/bank";
        gate.record("16_sharded_expert_pool_post_resident_alloc",
                    banks_under_limit && dr.ok && max_rel <= 1e-4f, oss.str());

        ctx.free_buffer(bx); ctx.free_buffer(by);
        pool.destroy();
        ctx.free_buffer(res_buf);
    }

    // -------------------------------------------------------------------------
    // Check 17: Mini Multi-Layer (2 Main Layers + 1 MTP/DSpark Layer) Synthetic E2E Forward Pass
    // -------------------------------------------------------------------------
    {
        // Compact synthetic DeepSeek-V4.1 geometry exercising EVERY shader in chain on GPU:
        //   Layer 0 (with Engram) -> Layer 1 (standard) -> Final RMSNorm -> BF16 LM Head -> Main Logits
        //   + MTP/DSpark Layer 0 (4 routed MXFP4 experts, top-2) -> Draft Logits
        const uint32_t D = 256, HC = 4, INTER = 128, HEADS = 4, HD = 64, ROPE = 32;
        const uint32_t N_ROUTED = 6, TOPK = 2, MTP_ROUTED = 4, MTP_TOPK = 2, VOCAB = 128;
        const uint32_t N1 = 8, N2 = 16, NIDX = 12, IDX_H = 4, IDX_D = 32;
        const float EPS = 1e-20f, HC_EPS = 1e-6f, SWIGLU_LIM = 10.0f, RSCALE = 1.5f;

        auto make_fp8_mat = [&](uint32_t rows, uint32_t cols) {
            std::vector<uint8_t> w(rows * cols), s((rows / 32) * (cols / 32));
            for (auto &b : w) {
                uint8_t v = (uint8_t)(rng() & 0xffu);
                if ((v & 0x7fu) == 0x7fu) v = 0x38u;
                // keep exponent small so activations stay well-scaled across layers
                uint8_t sign = v & 0x80u;
                uint8_t exp = (uint8_t)(3 + (v % 4));
                uint8_t mant = v & 7u;
                b = (uint8_t)(sign | (exp << 3) | mant);
            }
            for (auto &sc : s) sc = 124;  // 2^-3
            return std::make_pair(w, s);
        };
        auto make_mxfp4_mat = [&](uint32_t rows, uint32_t cols) {
            std::vector<uint8_t> w(rows * (cols / 2)), s(rows * (cols / 32));
            for (auto &b : w) b = (uint8_t)(rng() & 0xffu);
            for (auto &sc : s) sc = 122;  // 2^-5
            return std::make_pair(w, s);
        };

        auto cpu_gemv_fp8 = [&](const std::vector<uint8_t> &w, const std::vector<uint8_t> &s,
                                const std::vector<float> &x, uint32_t rows, uint32_t cols, bool rnd) {
            std::vector<float> y(rows, 0.0f);
            uint32_t nb = cols / 32;
            for (uint32_t r = 0; r < rows; r++) {
                float acc = 0.0f;
                for (uint32_t kb = 0; kb < nb; kb++) {
                    float p[32];
                    for (uint32_t j = 0; j < 32; j++) p[j] = x[kb * 32 + j] * e4m3_cpu(w[r * cols + kb * 32 + j]);
                    for (int o = 16; o > 0; o >>= 1)
                        for (int i = 0; i < o; i++) p[i] += p[i + o];
                    acc += p[0] * e8m0_cpu(s[(r / 32) * nb + kb]);
                }
                y[r] = rnd ? bf16r_cpu(acc) : acc;
            }
            return y;
        };
        auto cpu_gemv_mxfp4 = [&](const std::vector<uint8_t> &w, const std::vector<uint8_t> &s,
                                  const std::vector<float> &x, uint32_t rows, uint32_t cols) {
            std::vector<float> y(rows, 0.0f);
            uint32_t nb = cols / 32;
            for (uint32_t r = 0; r < rows; r++) {
                float acc = 0.0f;
                for (uint32_t kb = 0; kb < nb; kb++) {
                    float bsum = 0.0f;
                    const uint8_t *cb = &w[r * (cols / 2) + kb * 16];
                    for (int j = 0; j < 16; j++) {
                        bsum += x[kb * 32 + 2 * j + 0] * kFp4[cb[j] & 15u] +
                                x[kb * 32 + 2 * j + 1] * kFp4[cb[j] >> 4u];
                    }
                    acc += bsum * e8m0_cpu(s[r * nb + kb]);
                }
                y[r] = bf16r_cpu(acc);
            }
            return y;
        };
        auto cpu_act_quant = [&](const std::vector<float> &x) {
            std::vector<float> y(x.size());
            for (size_t b = 0; b < x.size() / 32; b++) {
                float amax = 1e-4f;
                for (size_t l = 0; l < 32; l++) amax = std::max(amax, std::fabs(x[b * 32 + l]));
                float sc = pow2_ceil_cpu(amax * (1.0f / 448.0f));
                for (size_t l = 0; l < 32; l++) {
                    float cl = std::min(std::max(x[b * 32 + l] / sc, -448.0f), 448.0f);
                    y[b * 32 + l] = bf16r_cpu(e4m3_round_cpu(cl) * sc);
                }
            }
            return y;
        };
        auto cpu_rms = [&](const std::vector<float> &x, const std::vector<float> &w) {
            double ss = 0.0;
            for (float v : x) ss += (double)v * v;
            float inv = 1.0f / std::sqrt((float)(ss / x.size()) + EPS);
            std::vector<float> y(x.size());
            for (size_t i = 0; i < x.size(); i++) y[i] = bf16r_cpu(w[i] * (x[i] * inv));
            return y;
        };

        // Shared synthetic tables for RoPE, KV cache, Engram, LM Head
        std::vector<float> cs(16 * ROPE);
        for (uint32_t p = 0; p < 16; p++) {
            for (uint32_t j = 0; j < ROPE / 2; j++) {
                float ang = (float)p * std::pow(10000.0f, -2.0f * j / (float)ROPE);
                cs[p * ROPE + 2 * j + 0] = std::cos(ang);
                cs[p * ROPE + 2 * j + 1] = std::sin(ang);
            }
        }
        std::vector<float> h_init(HC * D);
        for (auto &v : h_init) v = bf16r_cpu(dist(rng) * 0.5f);

        // Sharded expert pool holding ALL routed experts for Layer 0 (6), Layer 1 (6), and MTP 0 (4) = 16 experts
        const size_t w1_b = INTER * (D / 2), s1_b = INTER * (D / 32);
        const size_t w2_b = D * (INTER / 2), s2_b = D * (INTER / 32);
        const size_t off_w1 = 0;
        const size_t off_s1 = ((w1_b + 255) / 256) * 256;
        const size_t off_w3 = ((off_s1 + s1_b + 255) / 256) * 256;
        const size_t off_s3 = ((off_w3 + w1_b + 255) / 256) * 256;
        const size_t off_w2 = ((off_s3 + s1_b + 255) / 256) * 256;
        const size_t off_s2 = ((off_w2 + w2_b + 255) / 256) * 256;
        const size_t mini_slot = off_s2 + s2_b;

        VkExpertPool mini_pool;
        mini_pool.init(ctx, mini_slot, 1ULL * 1024 * 1024 * 1024, 16, 256 * 1024, true);

        // Run a single synthetic DeepSeek-V4.1 block on BOTH GPU (from h_gpu_in) and CPU (strictly from h_cpu_in)!
        auto run_block = [&](const std::vector<float> &h_gpu_in, const std::vector<float> &h_cpu_in,
                             bool with_engram, uint32_t n_routed, uint32_t topk, size_t pool_slot_base,
                             std::vector<float> &h_gpu_out, std::vector<float> &h_cpu_out) {
            // Prepare layer weights
            auto [wq_w, wq_s] = make_fp8_mat(HEADS * HD, D);
            auto [wo_w, wo_s] = make_fp8_mat(D, HEADS * HD);
            auto [sh1_w, sh1_s] = make_fp8_mat(INTER, D);
            auto [sh3_w, sh3_s] = make_fp8_mat(INTER, D);
            auto [sh2_w, sh2_s] = make_fp8_mat(D, INTER);
            std::vector<float> norm0(D, 1.0f), norm1(D, 1.0f);
            for (auto &v : norm0) v = 0.8f + 0.2f * std::fabs(dist(rng));
            for (auto &v : norm1) v = 0.8f + 0.2f * std::fabs(dist(rng));

            uint32_t mix = (2 + HC) * HC;
            std::vector<float> hc_fn0(mix * HC * D), hc_sc0 = {0.1f, 0.2f, 0.15f}, hc_ba0(mix, 0.0f);
            std::vector<float> hc_fn1(mix * HC * D), hc_sc1 = {0.1f, 0.2f, 0.15f}, hc_ba1(mix, 0.0f);
            for (auto &v : hc_fn0) v = dist(rng) * 0.02f;
            for (auto &v : hc_fn1) v = dist(rng) * 0.02f;

            std::vector<float> kv1(N1 * HD), kv2(N2 * HD), sink(HEADS, 0.1f);
            std::vector<float> idx_q(IDX_H * IDX_D), idx_k(N2 * IDX_D), idx_w(IDX_H, 0.5f);
            for (auto &v : kv1) v = bf16r_cpu(dist(rng) * 0.5f);
            for (auto &v : kv2) v = bf16r_cpu(dist(rng) * 0.5f);
            for (auto &v : idx_q) v = bf16r_cpu(dist(rng) * 0.5f);
            for (auto &v : idx_k) v = bf16r_cpu(dist(rng) * 0.5f);

            std::vector<uint16_t> router_w(n_routed * D);
            for (auto &h : router_w) h = f32_to_bf16_bits(dist(rng) * 0.2f);

            // Populate routed experts directly into sharded mini_pool slots
            struct ExpMats { std::vector<uint8_t> w1, s1, w3, s3, w2, s2; };
            std::vector<ExpMats> exps(n_routed);
            for (uint32_t e = 0; e < n_routed; e++) {
                std::tie(exps[e].w1, exps[e].s1) = make_mxfp4_mat(INTER, D);
                std::tie(exps[e].w3, exps[e].s3) = make_mxfp4_mat(INTER, D);
                std::tie(exps[e].w2, exps[e].s2) = make_mxfp4_mat(D, INTER);
                ExpertSlotRef sr = mini_pool.slot(pool_slot_base + e);
                std::memcpy(sr.host_ptr + off_w1, exps[e].w1.data(), w1_b);
                std::memcpy(sr.host_ptr + off_s1, exps[e].s1.data(), s1_b);
                std::memcpy(sr.host_ptr + off_w3, exps[e].w3.data(), w1_b);
                std::memcpy(sr.host_ptr + off_s3, exps[e].s3.data(), s1_b);
                std::memcpy(sr.host_ptr + off_w2, exps[e].w2.data(), w2_b);
                std::memcpy(sr.host_ptr + off_s2, exps[e].s2.data(), s2_b);
            }

            // Optional Engram on Layer 0
            std::vector<float> h_cur_cpu = h_cpu_in;
            VkBuf bh = ctx.alloc_buffer(HC * D * 4);
            VkBuf bh2 = ctx.alloc_buffer(HC * D * 4);
            std::memcpy(bh.mapped, h_gpu_in.data(), HC * D * 4);
            ctx.flush(bh);

            if (with_engram) {
                std::vector<float> ekv((HC + 1) * D), eqw(HC * D, 0.5f), ekw(HC * D, 0.5f);
                for (auto &v : ekv) v = bf16r_cpu(dist(rng) * 0.3f);
                // CPU Engram gate
                float inv_sqd = (float)(1.0 / std::sqrt((double)D));
                for (uint32_t j = 0; j < HC; j++) {
                    double hh = 0, kk = 0, dt = 0;
                    for (uint32_t i = 0; i < D; i++) {
                        float hj = h_cur_cpu[j * D + i], ky = ekv[j * D + i];
                        float w = eqw[j * D + i] * ekw[j * D + i];
                        hh += (double)hj * hj; kk += (double)ky * ky; dt += (double)hj * w * ky;
                    }
                    float rstd = (1.0f / std::sqrt((float)(hh / D) + EPS)) * (1.0f / std::sqrt((float)(kk / D) + EPS));
                    float dv = (float)dt * rstd * inv_sqd;
                    float gt = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dv), 1e-6f)), dv)));
                    for (uint32_t i = 0; i < D; i++) h_cur_cpu[j * D + i] = bf16r_cpu(h_cur_cpu[j * D + i] + gt * ekv[HC * D + i]);
                }
                // GPU Engram gate
                VkBuf be_kv = ctx.alloc_buffer(ekv.size() * 4), be_qw = ctx.alloc_buffer(eqw.size() * 4), be_kw = ctx.alloc_buffer(ekw.size() * 4);
                std::memcpy(be_kv.mapped, ekv.data(), ekv.size() * 4);
                std::memcpy(be_qw.mapped, eqw.data(), eqw.size() * 4);
                std::memcpy(be_kw.mapped, ekw.data(), ekw.size() * 4);
                struct { uint32_t dim, hc; float eps, inv_sqd; } epc = {D, HC, EPS, inv_sqd};
                ctx.run_sync(p_egate, {&bh, &be_kv, &be_qw, &be_kw}, &epc, sizeof(epc), HC);
                ctx.free_buffer(be_kv); ctx.free_buffer(be_qw); ctx.free_buffer(be_kw);
            }

            // Helper: HC Sinkhorn + hc_pre on GPU & CPU
            auto run_hc = [&](VkBuf &b_h, const std::vector<float> &h_cpu,
                              const std::vector<float> &fn, const std::vector<float> &sc, const std::vector<float> &ba,
                              VkBuf &b_pre, VkBuf &b_post, VkBuf &b_comb, VkBuf &b_xpre,
                              std::vector<float> &c_pre, std::vector<float> &c_post, std::vector<float> &c_comb, std::vector<float> &c_xpre) {
                uint32_t n = HC * D;
                double ss = 0;
                for (float v : h_cpu) ss += (double)v * v;
                float sq = 1.0f / std::sqrt((float)(ss / n) + EPS);
                std::vector<float> dots(mix, 0.0f);
                for (uint32_t m = 0; m < mix; m++) {
                    double a = 0;
                    for (uint32_t i = 0; i < n; i++) a += (double)fn[m * n + i] * h_cpu[i];
                    dots[m] = (float)a;
                }
                c_pre.resize(HC); c_post.resize(HC); c_comb.resize(HC * HC);
                for (uint32_t l = 0; l < HC; l++) {
                    c_pre[l] = 1.0f / (1.0f + std::exp(-(dots[l] * sq * sc[0] + ba[l]))) + HC_EPS;
                    c_post[l] = 2.0f / (1.0f + std::exp(-(dots[l + HC] * sq * sc[1] + ba[l + HC])));
                }
                for (uint32_t i = 0; i < HC * HC; i++) c_comb[i] = dots[2 * HC + i] * sq * sc[2] + ba[2 * HC + i];
                for (uint32_t j = 0; j < HC; j++) {
                    float mx = -1e30f;
                    for (uint32_t k = 0; k < HC; k++) mx = std::max(mx, c_comb[j * HC + k]);
                    float sum = 0;
                    for (uint32_t k = 0; k < HC; k++) { c_comb[j * HC + k] = std::exp(c_comb[j * HC + k] - mx); sum += c_comb[j * HC + k]; }
                    for (uint32_t k = 0; k < HC; k++) c_comb[j * HC + k] = c_comb[j * HC + k] / sum + HC_EPS;
                }
                for (uint32_t it = 0; it < 20; it++) {
                    if (it > 0) {
                        for (uint32_t j = 0; j < HC; j++) {
                            float sum = 0;
                            for (uint32_t k = 0; k < HC; k++) sum += c_comb[j * HC + k];
                            for (uint32_t k = 0; k < HC; k++) c_comb[j * HC + k] /= (sum + HC_EPS);
                        }
                    }
                    for (uint32_t k = 0; k < HC; k++) {
                        float sum = 0;
                        for (uint32_t j = 0; j < HC; j++) sum += c_comb[j * HC + k];
                        for (uint32_t j = 0; j < HC; j++) c_comb[j * HC + k] /= (sum + HC_EPS);
                    }
                }
                c_xpre.assign(D, 0.0f);
                for (uint32_t i = 0; i < D; i++) {
                    float a = 0;
                    for (uint32_t k = 0; k < HC; k++) a += c_pre[k] * h_cpu[k * D + i];
                    c_xpre[i] = bf16r_cpu(a);
                }

                VkBuf bfn = ctx.alloc_buffer(fn.size() * 4), bsc = ctx.alloc_buffer(sc.size() * 4), bba = ctx.alloc_buffer(ba.size() * 4);
                std::memcpy(bfn.mapped, fn.data(), fn.size() * 4);
                std::memcpy(bsc.mapped, sc.data(), sc.size() * 4);
                std::memcpy(bba.mapped, ba.data(), ba.size() * 4);
                struct { uint32_t hc, dim, iters; float neps, heps; } hpc = {HC, D, 20u, EPS, HC_EPS};
                struct { uint32_t dim, hc, mode; } apc = {D, HC, 0u};
                ctx.begin_cmd();
                ctx.dispatch(p_hc, {&b_h, &bfn, &bsc, &bba, &b_pre, &b_post, &b_comb}, &hpc, sizeof(hpc), 1);
                ctx.barrier();
                ctx.dispatch(p_hc_app, {&b_h, &b_xpre, &b_pre, &b_comb, &b_xpre}, &apc, sizeof(apc), div_up(D, 256));
                ctx.barrier();
                ctx.end_and_wait();
                ctx.free_buffer(bfn); ctx.free_buffer(bsc); ctx.free_buffer(bba);
            };

            VkBuf b_pre = ctx.alloc_buffer(HC * 4), b_post = ctx.alloc_buffer(HC * 4), b_comb = ctx.alloc_buffer(HC * HC * 4);
            VkBuf b_xpre = ctx.alloc_buffer(D * 4), b_xn = ctx.alloc_buffer(D * 4), b_xq = ctx.alloc_buffer(D * 4);
            std::vector<float> c_pre, c_post, c_comb, c_xpre;
            run_hc(bh, h_cur_cpu, hc_fn0, hc_sc0, hc_ba0, b_pre, b_post, b_comb, b_xpre, c_pre, c_post, c_comb, c_xpre);

            // Attention sublayer: RMSNorm -> act_quant -> FP8 Q -> RoPE -> DSA index+topk -> DSA sparse attn -> FP8 O -> hc_post
            std::vector<float> c_xn = cpu_rms(c_xpre, norm0);
            std::vector<float> c_xq = cpu_act_quant(c_xn);
            std::vector<float> c_q = cpu_gemv_fp8(wq_w, wq_s, c_xq, HEADS * HD, D, true);
            for (uint32_t h = 0; h < HEADS; h++) {
                for (uint32_t j = 0; j < ROPE / 2; j++) {
                    float c = cs[3 * ROPE + 2 * j], s = cs[3 * ROPE + 2 * j + 1];
                    size_t ix = h * HD + (HD - ROPE) + 2 * j;
                    float a = c_q[ix], b = c_q[ix + 1];
                    c_q[ix] = bf16r_cpu(a * c - b * s);
                    c_q[ix + 1] = bf16r_cpu(a * s + b * c);
                }
            }
            // DSA indexer + topk -> combine with window slots
            std::vector<float> c_isc(N2, 0.0f);
            for (uint32_t t = 0; t < N2; t++) {
                float acc = 0;
                for (uint32_t h = 0; h < IDX_H; h++) {
                    float a = 0;
                    for (uint32_t i = 0; i < IDX_D; i++) a += idx_q[h * IDX_D + i] * idx_k[t * IDX_D + i];
                    acc += bf16r_cpu(std::max(bf16r_cpu(a), 0.0f) * idx_w[h]);
                }
                c_isc[t] = bf16r_cpu(acc);
            }
            std::vector<uint32_t> ord(N2); std::iota(ord.begin(), ord.end(), 0u);
            std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                uint32_t ka = fkey_cpu(c_isc[a]), kb = fkey_cpu(c_isc[b]);
                return ka != kb ? ka > kb : a < b;
            });
            std::vector<int> c_idx(NIDX);
            for (uint32_t t = 0; t < N1; t++) c_idx[t] = (int)t;
            for (uint32_t t = 0; t < NIDX - N1; t++) c_idx[N1 + t] = (int)(N1 + ord[t]);

            float att_scale = 1.0f / std::sqrt((float)HD);
            std::vector<float> c_att(HEADS * HD, 0.0f);
            for (uint32_t h = 0; h < HEADS; h++) {
                std::vector<float> sc(NIDX); float mx = -1e30f;
                for (uint32_t t = 0; t < NIDX; t++) {
                    int r = c_idx[t];
                    const float *kv = (r < (int)N1) ? &kv1[r * HD] : &kv2[(r - N1) * HD];
                    float a = 0; for (uint32_t i = 0; i < HD; i++) a += c_q[h * HD + i] * kv[i];
                    sc[t] = a * att_scale; mx = std::max(mx, sc[t]);
                }
                std::vector<float> pr(NIDX); float denom = std::exp(sink[h] - mx);
                for (uint32_t t = 0; t < NIDX; t++) { float e = std::exp(sc[t] - mx); pr[t] = bf16r_cpu(e); denom += e; }
                for (uint32_t i = 0; i < HD; i++) {
                    float a = 0;
                    for (uint32_t t = 0; t < NIDX; t++) {
                        int r = c_idx[t];
                        const float *kv = (r < (int)N1) ? &kv1[r * HD] : &kv2[(r - N1) * HD];
                        a += pr[t] * kv[i];
                    }
                    c_att[h * HD + i] = bf16r_cpu(a / denom);
                }
            }
            std::vector<float> c_attq = cpu_act_quant(c_att);
            std::vector<float> c_o = cpu_gemv_fp8(wo_w, wo_s, c_attq, D, HEADS * HD, true);
            std::vector<float> c_hmid(HC * D);
            for (uint32_t i = 0; i < D; i++) {
                for (uint32_t j = 0; j < HC; j++) {
                    float a = c_post[j] * c_o[i];
                    for (uint32_t k = 0; k < HC; k++) a += c_comb[k * HC + j] * h_cur_cpu[k * D + i];
                    c_hmid[j * D + i] = bf16r_cpu(a);
                }
            }

            // GPU Attention sublayer
            VkBuf bn0 = ctx.alloc_buffer(D * 4), bwqw = ctx.alloc_buffer(wq_w.size()), bwqs = ctx.alloc_buffer(wq_s.size());
            VkBuf bwow = ctx.alloc_buffer(wo_w.size()), bwos = ctx.alloc_buffer(wo_s.size());
            VkBuf bq = ctx.alloc_buffer(HEADS * HD * 4), bcs = ctx.alloc_buffer(cs.size() * 4);
            VkBuf bkv1 = ctx.alloc_buffer(kv1.size() * 4), bkv2 = ctx.alloc_buffer(kv2.size() * 4);
            VkBuf bsink = ctx.alloc_buffer(HEADS * 4), bidx = ctx.alloc_buffer(NIDX * 4);
            VkBuf batt = ctx.alloc_buffer(HEADS * HD * 4), battq = ctx.alloc_buffer(HEADS * HD * 4), bo = ctx.alloc_buffer(D * 4);
            VkBuf biq = ctx.alloc_buffer(idx_q.size() * 4), bik = ctx.alloc_buffer(idx_k.size() * 4), biw = ctx.alloc_buffer(IDX_H * 4);
            VkBuf bisc = ctx.alloc_buffer(N2 * 4), bpks = ctx.alloc_buffer((NIDX - N1) * 4);
            std::memcpy(bn0.mapped, norm0.data(), D * 4);
            std::memcpy(bwqw.mapped, wq_w.data(), wq_w.size()); std::memcpy(bwqs.mapped, wq_s.data(), wq_s.size());
            std::memcpy(bwow.mapped, wo_w.data(), wo_w.size()); std::memcpy(bwos.mapped, wo_s.data(), wo_s.size());
            std::memcpy(bcs.mapped, cs.data(), cs.size() * 4);
            std::memcpy(bkv1.mapped, kv1.data(), kv1.size() * 4); std::memcpy(bkv2.mapped, kv2.data(), kv2.size() * 4);
            std::memcpy(bsink.mapped, sink.data(), HEADS * 4);
            std::memcpy(biq.mapped, idx_q.data(), idx_q.size() * 4);
            std::memcpy(bik.mapped, idx_k.data(), idx_k.size() * 4);
            std::memcpy(biw.mapped, idx_w.data(), IDX_H * 4);

            struct { uint32_t rows, dim; float eps; } rms_pc = {1u, D, EPS};
            uint32_t nb_d = D / 32;
            struct { uint32_t rows, k, ncol, round_out, gr, xs; } q_pc = {HEADS * HD, D, 1u, 1u, 0u, 0u};
            struct { uint32_t heads, width, rope, inverse, xstride, pos0; } rp_pc = {HEADS, HD, ROPE, 0u, HEADS * HD, 3u};
            struct { uint32_t n, heads, d; } is_pc = {N2, IDX_H, IDX_D};
            struct { uint32_t n, k; int offset; } tk_pc = {N2, NIDX - N1, (int)N1};
            ctx.begin_cmd();
            ctx.dispatch(p_rms, {&b_xpre, &bn0, &b_xn}, &rms_pc, sizeof(rms_pc), 1); ctx.barrier();
            ctx.dispatch(p_actq, {&b_xn, &b_xq}, &nb_d, sizeof(nb_d), div_up(nb_d, 8)); ctx.barrier();
            ctx.dispatch(p_fp8, {&bwqw, &bwqs, &b_xq, &bq}, &q_pc, sizeof(q_pc), div_up(HEADS * HD, 8)); ctx.barrier();
            ctx.dispatch(p_rope, {&bq, &bcs}, &rp_pc, sizeof(rp_pc), div_up(HEADS * (ROPE / 2), 256), 1); ctx.barrier();
            ctx.dispatch(p_idx_sc, {&biq, &bik, &biw, &bisc}, &is_pc, sizeof(is_pc), div_up(N2, 8)); ctx.barrier();
            ctx.dispatch(p_idx_tk, {&bisc, &bpks}, &tk_pc, sizeof(tk_pc), 1); ctx.barrier();
            ctx.end_and_wait();

            // Fill combined idx = [0..N1-1, gpu_picks...]
            int *idx_ptr = (int *)bidx.mapped;
            for (uint32_t t = 0; t < N1; t++) idx_ptr[t] = (int)t;
            std::memcpy(idx_ptr + N1, bpks.mapped, (NIDX - N1) * 4);
            struct { uint32_t heads, d, n1, n_idx; float scale; } att_pc = {HEADS, HD, N1, NIDX, att_scale};
            uint32_t nb_att = (HEADS * HD) / 32;
            struct { uint32_t rows, k, ncol, round_out, gr, xs; } o_pc = {D, HEADS * HD, 1u, 1u, 0u, 0u};
            struct { uint32_t dim, hc, mode; } hpost_pc = {D, HC, 1u};
            ctx.begin_cmd();
            ctx.dispatch(p_dsa_att, {&bq, &bkv1, &bkv2, &bidx, &bsink, &batt}, &att_pc, sizeof(att_pc), HEADS); ctx.barrier();
            ctx.dispatch(p_actq, {&batt, &battq}, &nb_att, sizeof(nb_att), div_up(nb_att, 8)); ctx.barrier();
            ctx.dispatch(p_fp8, {&bwow, &bwos, &battq, &bo}, &o_pc, sizeof(o_pc), div_up(D, 8)); ctx.barrier();
            ctx.dispatch(p_hc_app, {&bh, &bo, &b_post, &b_comb, &bh2}, &hpost_pc, sizeof(hpost_pc), div_up(D, 256)); ctx.barrier();
            ctx.end_and_wait();

            // FFN sublayer: HC -> RMSNorm -> Router -> sqrt_softplus -> TopK MXFP4 routed experts (from sharded pool!) + FP8 shared expert -> moe_sum -> hc_post
            run_hc(bh2, c_hmid, hc_fn1, hc_sc1, hc_ba1, b_pre, b_post, b_comb, b_xpre, c_pre, c_post, c_comb, c_xpre);
            std::vector<float> c_fn = cpu_rms(c_xpre, norm1);
            std::vector<float> c_fq = cpu_act_quant(c_fn);

            // Router logits (BF16 GEMV) + sqrt_softplus
            std::vector<float> c_rlog(n_routed, 0.0f), c_rsc(n_routed, 0.0f);
            for (uint32_t r = 0; r < n_routed; r++) {
                float a = 0;
                for (uint32_t i = 0; i < D; i++) a += c_fn[i] * bf16_bits_to_f32(router_w[r * D + i]);
                c_rlog[r] = a;
                c_rsc[r] = std::sqrt(a > 20.0f ? a : std::log1p(std::exp(a)));
            }
            VkBuf bn1 = ctx.alloc_buffer(D * 4), brw = ctx.alloc_buffer(router_w.size() * 2);
            VkBuf brlog = ctx.alloc_buffer(n_routed * 4), brsc = ctx.alloc_buffer(n_routed * 4);
            std::memcpy(bn1.mapped, norm1.data(), D * 4);
            std::memcpy(brw.mapped, router_w.data(), router_w.size() * 2);
            struct { uint32_t rows, k, ncol, round_out; } r_pc = {n_routed, D, 1u, 0u};
            ctx.begin_cmd();
            ctx.dispatch(p_rms, {&b_xpre, &bn1, &b_xn}, &rms_pc, sizeof(rms_pc), 1); ctx.barrier();
            ctx.dispatch(p_actq, {&b_xn, &b_xq}, &nb_d, sizeof(nb_d), div_up(nb_d, 8)); ctx.barrier();
            ctx.dispatch(p_bf16, {&brw, &b_xn, &brlog}, &r_pc, sizeof(r_pc), div_up(n_routed, 8)); ctx.barrier();
            ctx.dispatch(p_router, {&brlog, &brsc}, &n_routed, sizeof(n_routed), div_up(n_routed, 256)); ctx.barrier();
            ctx.end_and_wait();

            // Select top-K routed experts independently on GPU (from gpu_rsc) and CPU (from c_rsc)
            const float *gpu_rsc = (const float *)brsc.mapped;
            std::vector<uint32_t> eord(n_routed), ceord(n_routed);
            std::iota(eord.begin(), eord.end(), 0u);
            std::iota(ceord.begin(), ceord.end(), 0u);
            std::stable_sort(eord.begin(), eord.end(), [&](uint32_t a, uint32_t b) { return gpu_rsc[a] > gpu_rsc[b]; });
            std::stable_sort(ceord.begin(), ceord.end(), [&](uint32_t a, uint32_t b) { return c_rsc[a] > c_rsc[b]; });
            float wsum = EPS, cwsum = EPS;
            for (uint32_t j = 0; j < topk; j++) { wsum += gpu_rsc[eord[j]]; cwsum += c_rsc[ceord[j]]; }
            std::vector<float> rw(topk), crw(topk);
            for (uint32_t j = 0; j < topk; j++) {
                rw[j] = (gpu_rsc[eord[j]] / wsum) * RSCALE;
                crw[j] = (c_rsc[ceord[j]] / cwsum) * RSCALE;
            }

            // CPU routed + shared FFN (strictly from CPU routing ceord/crw!)
            std::vector<float> c_exp_out(topk * D, 0.0f);
            for (uint32_t j = 0; j < topk; j++) {
                uint32_t e = ceord[j];
                auto g = cpu_gemv_mxfp4(exps[e].w1, exps[e].s1, c_fq, INTER, D);
                auto u = cpu_gemv_mxfp4(exps[e].w3, exps[e].s3, c_fq, INTER, D);
                std::vector<float> mid(INTER);
                for (uint32_t i = 0; i < INTER; i++) {
                    float gv = std::min(g[i], SWIGLU_LIM), uv = std::min(std::max(u[i], -SWIGLU_LIM), SWIGLU_LIM);
                    mid[i] = bf16r_cpu((gv / (1.0f + std::exp(-gv))) * uv * crw[j]);
                }
                auto midq = cpu_act_quant(mid);
                auto d_out = cpu_gemv_mxfp4(exps[e].w2, exps[e].s2, midq, D, INTER);
                std::memcpy(&c_exp_out[j * D], d_out.data(), D * 4);
            }
            auto c_shg = cpu_gemv_fp8(sh1_w, sh1_s, c_fq, INTER, D, true);
            auto c_shu = cpu_gemv_fp8(sh3_w, sh3_s, c_fq, INTER, D, true);
            std::vector<float> c_shmid(INTER);
            for (uint32_t i = 0; i < INTER; i++) {
                float gv = std::min(c_shg[i], SWIGLU_LIM), uv = std::min(std::max(c_shu[i], -SWIGLU_LIM), SWIGLU_LIM);
                c_shmid[i] = bf16r_cpu((gv / (1.0f + std::exp(-gv))) * uv);
            }
            auto c_shmidq = cpu_act_quant(c_shmid);
            auto c_sho = cpu_gemv_fp8(sh2_w, sh2_s, c_shmidq, D, INTER, true);
            std::vector<float> c_ffn(D);
            for (uint32_t i = 0; i < D; i++) {
                float a = c_sho[i];
                for (uint32_t j = 0; j < topk; j++) a += c_exp_out[j * D + i];
                c_ffn[i] = bf16r_cpu(a);
            }
            h_cpu_out.assign(HC * D, 0.0f);
            for (uint32_t i = 0; i < D; i++) {
                for (uint32_t j = 0; j < HC; j++) {
                    float a = c_post[j] * c_ffn[i];
                    for (uint32_t k = 0; k < HC; k++) a += c_comb[k * HC + j] * c_hmid[k * D + i];
                    h_cpu_out[j * D + i] = bf16r_cpu(a);
                }
            }

            // GPU routed (via sharded mini_pool slices!) + shared FFN + moe_sum + hc_post
            VkBuf bg = ctx.alloc_buffer(topk * INTER * 4), bu = ctx.alloc_buffer(topk * INTER * 4);
            VkBuf bmid = ctx.alloc_buffer(topk * INTER * 4), bmidq = ctx.alloc_buffer(topk * INTER * 4);
            VkBuf brw_v = ctx.alloc_buffer(topk * 4), beo = ctx.alloc_buffer(topk * D * 4);
            VkBuf bsh1w = ctx.alloc_buffer(sh1_w.size()), bsh1s = ctx.alloc_buffer(sh1_s.size());
            VkBuf bsh3w = ctx.alloc_buffer(sh3_w.size()), bsh3s = ctx.alloc_buffer(sh3_s.size());
            VkBuf bsh2w = ctx.alloc_buffer(sh2_w.size()), bsh2s = ctx.alloc_buffer(sh2_s.size());
            VkBuf bshg = ctx.alloc_buffer(INTER * 4), bshu = ctx.alloc_buffer(INTER * 4), bshone = ctx.alloc_buffer(4);
            VkBuf bshm = ctx.alloc_buffer(INTER * 4), bshmq = ctx.alloc_buffer(INTER * 4), bsho = ctx.alloc_buffer(D * 4), bffn = ctx.alloc_buffer(D * 4);
            std::memcpy(brw_v.mapped, rw.data(), topk * 4);
            std::memcpy(bsh1w.mapped, sh1_w.data(), sh1_w.size()); std::memcpy(bsh1s.mapped, sh1_s.data(), sh1_s.size());
            std::memcpy(bsh3w.mapped, sh3_w.data(), sh3_w.size()); std::memcpy(bsh3s.mapped, sh3_s.data(), sh3_s.size());
            std::memcpy(bsh2w.mapped, sh2_w.data(), sh2_w.size()); std::memcpy(bsh2s.mapped, sh2_s.data(), sh2_s.size());
            *(float *)bshone.mapped = 1.0f;

            struct { uint32_t rows, k, ncol, round_out; } up_pc = {INTER, D, 1u, 1u};
            struct { uint32_t rows, k, ncol, round_out; } dn_pc = {D, INTER, 1u, 1u};
            struct { uint32_t rows, k, ncol, round_out, gr, xs; } sh_up_pc = {INTER, D, 1u, 1u, 0u, 0u};
            struct { uint32_t rows, k, ncol, round_out, gr, xs; } sh_dn_pc = {D, INTER, 1u, 1u, 0u, 0u};
            struct { uint32_t n, count; float limit; } sw_pc = {INTER, topk, SWIGLU_LIM};
            struct { uint32_t n, count; float limit; } shsw_pc = {INTER, 1u, SWIGLU_LIM};
            uint32_t nb_rmid = (topk * INTER) / 32, nb_shmid = INTER / 32;
            struct { uint32_t dim, K; } ms_pc = {D, topk};

            ctx.begin_cmd();
            for (uint32_t j = 0; j < topk; j++) {
                size_t sl = pool_slot_base + eord[j];
                VkBufSlice gx = {&b_xq, 0, VK_WHOLE_SIZE};
                VkBufSlice gy = {&bg, j * INTER * 4, INTER * 4};
                VkBufSlice uy = {&bu, j * INTER * 4, INTER * 4};
                ctx.dispatch_slices(p_mxfp4, {mini_pool.subslice(sl, off_w1, w1_b), mini_pool.subslice(sl, off_s1, s1_b), gx, gy},
                                    &up_pc, sizeof(up_pc), div_up(INTER, 8));
                ctx.dispatch_slices(p_mxfp4, {mini_pool.subslice(sl, off_w3, w1_b), mini_pool.subslice(sl, off_s3, s1_b), gx, uy},
                                    &up_pc, sizeof(up_pc), div_up(INTER, 8));
            }
            ctx.dispatch(p_fp8, {&bsh1w, &bsh1s, &b_xq, &bshg}, &sh_up_pc, sizeof(sh_up_pc), div_up(INTER, 8));
            ctx.dispatch(p_fp8, {&bsh3w, &bsh3s, &b_xq, &bshu}, &sh_up_pc, sizeof(sh_up_pc), div_up(INTER, 8));
            ctx.barrier();
            ctx.dispatch(p_swiglu, {&bg, &bu, &brw_v, &bmid}, &sw_pc, sizeof(sw_pc), div_up(INTER, 256), topk);
            ctx.dispatch(p_swiglu, {&bshg, &bshu, &bshone, &bshm}, &shsw_pc, sizeof(shsw_pc), div_up(INTER, 256), 1);
            ctx.barrier();
            ctx.dispatch(p_actq, {&bmid, &bmidq}, &nb_rmid, sizeof(nb_rmid), div_up(nb_rmid, 8));
            ctx.dispatch(p_actq, {&bshm, &bshmq}, &nb_shmid, sizeof(nb_shmid), div_up(nb_shmid, 8));
            ctx.barrier();
            for (uint32_t j = 0; j < topk; j++) {
                size_t sl = pool_slot_base + eord[j];
                VkBufSlice mx = {&bmidq, j * INTER * 4, INTER * 4};
                VkBufSlice my = {&beo, j * D * 4, D * 4};
                ctx.dispatch_slices(p_mxfp4, {mini_pool.subslice(sl, off_w2, w2_b), mini_pool.subslice(sl, off_s2, s2_b), mx, my},
                                    &dn_pc, sizeof(dn_pc), div_up(D, 8));
            }
            ctx.dispatch(p_fp8, {&bsh2w, &bsh2s, &bshmq, &bsho}, &sh_dn_pc, sizeof(sh_dn_pc), div_up(D, 8));
            ctx.barrier();
            ctx.dispatch(p_moe_sum, {&beo, &bsho, &bffn}, &ms_pc, sizeof(ms_pc), div_up(D, 256)); ctx.barrier();
            ctx.dispatch(p_hc_app, {&bh2, &bffn, &b_post, &b_comb, &bh}, &hpost_pc, sizeof(hpost_pc), div_up(D, 256)); ctx.barrier();
            ctx.end_and_wait();

            h_gpu_out.resize(HC * D);
            std::memcpy(h_gpu_out.data(), bh.mapped, HC * D * 4);

            ctx.free_buffer(bh); ctx.free_buffer(bh2);
            ctx.free_buffer(b_pre); ctx.free_buffer(b_post); ctx.free_buffer(b_comb);
            ctx.free_buffer(b_xpre); ctx.free_buffer(b_xn); ctx.free_buffer(b_xq);
            ctx.free_buffer(bn0); ctx.free_buffer(bwqw); ctx.free_buffer(bwqs);
            ctx.free_buffer(bwow); ctx.free_buffer(bwos);
            ctx.free_buffer(bq); ctx.free_buffer(bcs); ctx.free_buffer(bkv1); ctx.free_buffer(bkv2);
            ctx.free_buffer(bsink); ctx.free_buffer(bidx); ctx.free_buffer(batt); ctx.free_buffer(battq); ctx.free_buffer(bo);
            ctx.free_buffer(biq); ctx.free_buffer(bik); ctx.free_buffer(biw); ctx.free_buffer(bisc); ctx.free_buffer(bpks);
            ctx.free_buffer(bn1); ctx.free_buffer(brw); ctx.free_buffer(brlog); ctx.free_buffer(brsc);
            ctx.free_buffer(bg); ctx.free_buffer(bu); ctx.free_buffer(bmid); ctx.free_buffer(bmidq);
            ctx.free_buffer(brw_v); ctx.free_buffer(beo);
            ctx.free_buffer(bsh1w); ctx.free_buffer(bsh1s); ctx.free_buffer(bsh3w); ctx.free_buffer(bsh3s);
            ctx.free_buffer(bsh2w); ctx.free_buffer(bsh2s);
            ctx.free_buffer(bshg); ctx.free_buffer(bshu); ctx.free_buffer(bshone);
            ctx.free_buffer(bshm); ctx.free_buffer(bshmq); ctx.free_buffer(bsho); ctx.free_buffer(bffn);
        };

        // Run Layer 0 (with Engram) -> Layer 1 (standard) -> MTP/DSpark Draft Layer 0
        // GPU and CPU chains advance completely independently from h_init!
        std::vector<float> l0_gpu, l0_cpu, l1_gpu, l1_cpu, mtp_gpu, mtp_cpu;
        run_block(h_init, h_init, true, N_ROUTED, TOPK, 0, l0_gpu, l0_cpu);
        run_block(l0_gpu, l0_cpu, false, N_ROUTED, TOPK, N_ROUTED, l1_gpu, l1_cpu);
        run_block(l1_gpu, l1_cpu, false, MTP_ROUTED, MTP_TOPK, 2 * N_ROUTED, mtp_gpu, mtp_cpu);

        // Final LM head (BF16 GEMV) on Layer 1 output (main logits) and MTP output (draft logits)
        std::vector<uint16_t> head_w(VOCAB * D);
        for (auto &h : head_w) h = f32_to_bf16_bits(dist(rng) * 0.3f);
        auto run_head = [&](const std::vector<float> &h_stream) {
            // Collapse HC streams by mean (matching STBLarge final hidden stream collapse)
            std::vector<float> x(D, 0.0f);
            for (uint32_t i = 0; i < D; i++) {
                float a = 0; for (uint32_t k = 0; k < HC; k++) a += h_stream[k * D + i];
                x[i] = bf16r_cpu(a / (float)HC);
            }
            VkBuf bw = ctx.alloc_buffer(head_w.size() * 2), bx = ctx.alloc_buffer(D * 4), by = ctx.alloc_buffer(VOCAB * 4);
            std::memcpy(bw.mapped, head_w.data(), head_w.size() * 2);
            std::memcpy(bx.mapped, x.data(), D * 4);
            struct { uint32_t rows, k, ncol, round_out; } hpc = {VOCAB, D, 1u, 0u};
            ctx.run_sync(p_bf16, {&bw, &bx, &by}, &hpc, sizeof(hpc), div_up(VOCAB, 8));
            std::vector<float> out(VOCAB);
            std::memcpy(out.data(), by.mapped, VOCAB * 4);
            ctx.free_buffer(bw); ctx.free_buffer(bx); ctx.free_buffer(by);
            return out;
        };
        auto run_head_cpu = [&](const std::vector<float> &h_stream) {
            std::vector<float> x(D, 0.0f);
            for (uint32_t i = 0; i < D; i++) {
                float a = 0; for (uint32_t k = 0; k < HC; k++) a += h_stream[k * D + i];
                x[i] = bf16r_cpu(a / (float)HC);
            }
            std::vector<float> out(VOCAB, 0.0f);
            for (uint32_t r = 0; r < VOCAB; r++) {
                float a = 0; for (uint32_t i = 0; i < D; i++) a += x[i] * bf16_bits_to_f32(head_w[r * D + i]);
                out[r] = a;
            }
            return out;
        };

        auto main_logits_g = run_head(l1_gpu), main_logits_c = run_head_cpu(l1_cpu);
        auto draft_logits_g = run_head(mtp_gpu), draft_logits_c = run_head_cpu(mtp_cpu);

        auto argmax_of = [](const std::vector<float> &v) {
            return (int)(std::max_element(v.begin(), v.end()) - v.begin());
        };
        int main_tok_g = argmax_of(main_logits_g), main_tok_c = argmax_of(main_logits_c);
        int draft_tok_g = argmax_of(draft_logits_g), draft_tok_c = argmax_of(draft_logits_c);

        auto dl0 = compare_arrays(l0_gpu.data(), l0_cpu.data(), l0_cpu.size());
        auto dl1 = compare_arrays(l1_gpu.data(), l1_cpu.data(), l1_cpu.size());
        auto dmtp = compare_arrays(mtp_gpu.data(), mtp_cpu.data(), mtp_cpu.size());
        auto dml = compare_arrays(main_logits_g.data(), main_logits_c.data(), VOCAB);
        auto ddl = compare_arrays(draft_logits_g.data(), draft_logits_c.data(), VOCAB);

        std::ostringstream oss;
        oss << std::scientific << std::setprecision(2)
            << "2L+1MTP(shardedBanks=" << mini_pool.num_banks() << ") "
            << "L0_maxAbs=" << dl0.max_abs << " L1_maxAbs=" << dl1.max_abs << " MTP_maxAbs=" << dmtp.max_abs
            << " mainLogitsMaxAbs=" << dml.max_abs << " draftLogitsMaxAbs=" << ddl.max_abs
            << " argmaxMain=" << main_tok_g << "/" << main_tok_c
            << " argmaxDraft=" << draft_tok_g << "/" << draft_tok_c;
        gate.record("17_mini_multilayer_plus_mtp_forward",
                    dl0.max_abs <= 1e-2f && dl1.max_abs <= 1e-2f && dmtp.max_abs <= 1e-2f &&
                    main_tok_g == main_tok_c && draft_tok_g == draft_tok_c, oss.str());

        mini_pool.destroy();
    }

    // 18. Independent asymmetric permutation check for hc_apply (catches comb vs comb^T transpose)
    // Official inference/model.py:967 & stbl/ops/hc_mhc.cu:125: out[j] = sum_k comb[k, j] * res[k].
    // With post=0, res=[1,2,3,4], comb rows=[e2,e3,e4,e1] (1-based), expect [4,1,2,3], NOT [2,3,4,1].
    {
        const uint32_t HC = 4, D = 8;
        VkBuf b_res = ctx.alloc_buffer(HC * D * 4);
        VkBuf b_sub = ctx.alloc_buffer(D * 4);
        VkBuf b_post = ctx.alloc_buffer(HC * 4);
        VkBuf b_comb = ctx.alloc_buffer(HC * HC * 4);
        VkBuf b_out = ctx.alloc_buffer(HC * D * 4);
        float *res = (float *)b_res.mapped;
        float *sub = (float *)b_sub.mapped;
        float *post = (float *)b_post.mapped;
        float *comb = (float *)b_comb.mapped;
        std::memset(sub, 0, D * 4);
        std::memset(post, 0, HC * 4);
        std::memset(comb, 0, HC * HC * 4);
        for (uint32_t s = 0; s < HC; s++)
            for (uint32_t d = 0; d < D; d++) res[s * D + d] = (float)(s + 1);
        // comb rows = [e2, e3, e4, e1] (one-based) -> (0,1)=1, (1,2)=1, (2,3)=1, (3,0)=1
        comb[0 * HC + 1] = 1.0f;
        comb[1 * HC + 2] = 1.0f;
        comb[2 * HC + 3] = 1.0f;
        comb[3 * HC + 0] = 1.0f;
        struct { uint32_t dim, hc, mode; } pc = {D, HC, 1u};
        ctx.run_sync(p_hc_app, {&b_res, &b_sub, &b_post, &b_comb, &b_out}, &pc, sizeof(pc), 1);
        const float *out = (const float *)b_out.mapped;
        const float expect[4] = {4.0f, 1.0f, 2.0f, 3.0f};
        bool ok = true;
        for (uint32_t s = 0; s < HC; s++)
            for (uint32_t d = 0; d < D; d++)
                if (out[s * D + d] != expect[s]) ok = false;
        std::ostringstream oss;
        oss << "got=[" << out[0] << "," << out[D] << "," << out[2 * D] << "," << out[3 * D]
            << "] expect=[4,1,2,3]";
        gate.record("18_hc_post_asymmetric_perm", ok, oss.str());
        ctx.free_buffer(b_res); ctx.free_buffer(b_sub); ctx.free_buffer(b_post);
        ctx.free_buffer(b_comb); ctx.free_buffer(b_out);
    }

    ctx.destroy_pipeline(p_verify);
    ctx.destroy_pipeline(p_mxfp4);
    ctx.destroy_pipeline(p_fp8);
    ctx.destroy_pipeline(p_bf16);
    ctx.destroy_pipeline(p_actq);
    ctx.destroy_pipeline(p_rms);
    ctx.destroy_pipeline(p_swiglu);
    ctx.destroy_pipeline(p_rope);
    ctx.destroy_pipeline(p_router);
    ctx.destroy_pipeline(p_hc);
    ctx.destroy_pipeline(p_erows);
    ctx.destroy_pipeline(p_egate);
    ctx.destroy_pipeline(p_idx_sc);
    ctx.destroy_pipeline(p_idx_tk);
    ctx.destroy_pipeline(p_dsa_att);
    ctx.destroy_pipeline(p_hc_app);
    ctx.destroy_pipeline(p_moe_sum);
    if (p_bf16_cm.pipeline) ctx.destroy_pipeline(p_bf16_cm);

    std::cout << "=== SUMMARY: " << gate.passed << " passed, " << gate.failed << " failed ===\n";
    return gate.failed == 0 ? 0 : 1;
}
