// The GEMV probe of the Phase 0 benchmark (`--only gemv_probe`).
//
// phase0_bench.mm includes this file once, after its own helpers; it is not a header for anything
// else. The probe looks for what moves the F11-to-BF16 ratio of a GEMV case from run to run. It
// times the same two kernels on the same pools as the GEMV suite and changes one thing at a time:
// how long the GPU worked before the timed runs, the size of a threadgroup, and the share of
// exception codes in the weights.
//
// A cell differs from a case of the GEMV suite in how it is timed. The machine idles for a fixed
// time first, so every cell starts from the same state. BF16 and F11 command buffers then take
// turns, and the kernel that goes first changes every round, so neither kernel is always the one
// measured later. The suite times all of BF16 and then all of F11.

namespace {

constexpr int kProbeRounds = 9;            // timed command buffers per kernel in a cell
constexpr double kProbeIdleMs = 500.0;     // idle time before a cell
constexpr double kProbeWarmupMs = 250.0;   // warm-up of the cells that vary something else

struct ProbeShape {
    const char* key;
    const char* label;
    int n_pool;
    int batch;
    int rows;
    int k;
    int pipe_n;  // dispatches in a command buffer
};

// The three cases of the GEMV suite the probe repeats, with the suite's pools and pipelines.
// Across three runs on an M5 Ultra the first two moved (0.58x to 1.33x and 0.61x to 1.01x)
// while the third stayed within 1.24x to 1.28x.
const ProbeShape kProbeShapes[] = {
    {"lm_head", "lm_head [248320,2048]", 2, 1, 248320, 2048, 4},
    {"gate_up", "8x gate_up [1024,2048]", 192, 8, 1024, 2048, 24},
    {"dense", "dense [6144,2048]", 32, 1, 6144, 2048, 32},
};

struct ProbeKernels {
    std::string name = "phase0";  // "phase0": the suite's kernels; "probe": phase0_probe_kernels.metal
    int threads = 128;            // per threadgroup
    id<MTLComputePipelineState> bf16 = nil;
    id<MTLComputePipelineState> f11 = nil;
    std::string skipped;          // why this size cannot run on the device; empty when it can
};

struct ProbeCell {
    std::string id;
    std::string axis;
    std::string shape;
    std::string label;
    std::string kernels;
    int rows = 0;
    int k = 0;
    int batch = 0;
    int pipe_n = 0;
    int threads = 128;
    double exc_pct = 0;
    double direct_group_pct = 0;
    double warmup_ms = 0;
    double warmup_gpu_ms = 0;
    int warmup_buffers = 0;
    bool compared = false;  // only the probe's own kernels are compared with the originals
    bool outputs_match = false;
    bool timed = false;
    std::vector<double> bf16_run_us;  // microseconds per dispatch, in the order they were taken
    std::vector<double> f11_run_us;
    double bf16_us = 0;
    double f11_us = 0;
    double speedup = 0;
    std::string thermal;
};

// One command buffer of `n` dispatches of one kernel over the pool, encoded as the GEMV suite
// encodes them. Returns the GPU time of the buffer in seconds.
double probe_run_buffer(const MetalCtx& ctx, const EncodedPool& pool, const ProbeShape& sh, const ProbeKernels& ks,
                        bool f11, id<MTLBuffer> xBuf, id<MTLBuffer> yBuf, int n, int first) {
    // A SIMD-group of 32 threads computes four rows, eight threads a row.
    const int rows_per_group = ks.threads / 8;
    const MTLSize grid = MTLSizeMake((sh.rows + rows_per_group - 1) / rows_per_group, sh.batch, 1);
    const MTLSize tg = MTLSizeMake(ks.threads, 1, 1);
    const size_t y_bytes = static_cast<size_t>(sh.batch) * sh.rows * 4;
    const int n_batches = sh.n_pool / sh.batch;
    const uint32_t rows = static_cast<uint32_t>(sh.rows);
    const uint32_t k = static_cast<uint32_t>(sh.k);
    double gpu_s = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (f11) {
            [enc setComputePipelineState:ks.f11];
            [enc setBuffer:pool.f11Buf offset:0 atIndex:0];
            [enc setBuffer:pool.escBuf offset:0 atIndex:1];
            [enc setBuffer:xBuf offset:0 atIndex:2];
        } else {
            [enc setComputePipelineState:ks.bf16];
            [enc setBuffer:pool.bf16Buf offset:0 atIndex:0];
            [enc setBuffer:xBuf offset:0 atIndex:1];
        }
        for (int p = 0; p < n; ++p) {
            const uint32_t base_idx = static_cast<uint32_t>(((first + p) % n_batches) * sh.batch);
            const NSUInteger y_off = static_cast<NSUInteger>(p % sh.pipe_n) * y_bytes;
            if (f11) {
                F11GemvParams fp{rows, k, static_cast<uint32_t>(pool.expert_bytes), rows, k, base_idx};
                [enc setBuffer:yBuf offset:y_off atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            } else {
                GemvParams gp{rows, k, rows * k, rows, k, base_idx};
                [enc setBuffer:yBuf offset:y_off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            }
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cb error];
            fprintf(stderr, "FATAL: a probe command buffer did not complete: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            exit(1);
        }
        gpu_s = [cb GPUEndTime] - [cb GPUStartTime];
    }
    return gpu_s;
}

// Whether `ks` returns what the suite's kernels return for the first batch of the pool, bit for
// bit, for BF16 and for F11. The two buffers start out different, so a row neither kernel wrote
// counts as a difference.
bool probe_outputs_match(const MetalCtx& ctx, const EncodedPool& pool, const ProbeShape& sh, const ProbeKernels& ref,
                         const ProbeKernels& ks, id<MTLBuffer> xBuf) {
    const size_t y_bytes = static_cast<size_t>(sh.batch) * sh.rows * 4;
    id<MTLBuffer> yRef = [ctx.device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> yGot = [ctx.device newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
    if (!yRef || !yGot) {
        fprintf(stderr, "FATAL: cannot allocate the probe's comparison buffers (%zu bytes each)\n", y_bytes);
        exit(1);
    }
    for (const bool f11 : {false, true}) {
        memset([yRef contents], 0xa5, y_bytes);
        memset([yGot contents], 0x5a, y_bytes);
        probe_run_buffer(ctx, pool, sh, ref, f11, xBuf, yRef, 1, 0);
        probe_run_buffer(ctx, pool, sh, ks, f11, xBuf, yGot, 1, 0);
        if (memcmp([yRef contents], [yGot contents], y_bytes) != 0) return false;
    }
    return true;
}

// The share of SIMD-groups whose exceptions do not fit the 1 KiB a group stages in threadgroup
// memory. Their threads read the exception list directly, which is the slower path of gemv_f11_k.
double probe_direct_group_pct(const EncodedPool& pool) {
    const uint8_t* f11_ptr = static_cast<const uint8_t*>([pool.f11Buf contents]);
    const uint64_t dense = f11::dense_bytes_k(pool.rows, pool.k);
    const int groups = pool.rows / 4;
    uint64_t direct = 0;
    for (int m = 0; m < pool.n_mats; ++m) {
        const uint8_t* recs = f11_ptr + static_cast<uint64_t>(m) * pool.expert_bytes + dense;
        for (int g = 0; g < groups; ++g) {
            f11::RecK r0{}, r3{};
            memcpy(&r0, recs + static_cast<size_t>(g * 4) * f11::kRecK, sizeof(f11::RecK));
            memcpy(&r3, recs + static_cast<size_t>(g * 4 + 3) * f11::kRecK, sizeof(f11::RecK));
            const uint32_t s0a = r0.start & ~3u;
            const uint32_t s1 = r3.start + r3.n;
            if (((s1 - s0a) >> 2) + 2u > 256u) ++direct;
        }
    }
    return 100.0 * static_cast<double>(direct) / (static_cast<double>(pool.n_mats) * groups);
}

ProbeCell probe_cell(const char* axis, const std::string& point, const ProbeShape& sh, const EncodedPool& pool,
                     const ProbeKernels& ks, double warmup_ms) {
    ProbeCell cell;
    cell.axis = axis;
    cell.shape = sh.key;
    cell.id = std::string(axis) + "/" + sh.key + "/" + point;
    cell.label = sh.label;
    cell.kernels = ks.name;
    cell.rows = sh.rows;
    cell.k = sh.k;
    cell.batch = sh.batch;
    cell.pipe_n = sh.pipe_n;
    cell.threads = ks.threads;
    cell.exc_pct = pool.avg_exc_rate * 100.0;
    cell.direct_group_pct = probe_direct_group_pct(pool);
    cell.warmup_ms = warmup_ms;
    return cell;
}

void probe_time_cell(const MetalCtx& ctx, const EncodedPool& pool, const ProbeShape& sh, const ProbeKernels& ks,
                     id<MTLBuffer> xBuf, id<MTLBuffer> yBuf, ProbeCell& cell) {
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(kProbeIdleMs));

    const int max_buffers = 4096;  // a GPU clock that reports no time must not hang the run
    while (cell.warmup_gpu_ms < cell.warmup_ms && cell.warmup_buffers < max_buffers) {
        const bool f11 = (cell.warmup_buffers & 1) != 0;
        cell.warmup_gpu_ms += 1e3 * probe_run_buffer(ctx, pool, sh, ks, f11, xBuf, yBuf, sh.pipe_n,
                                                     cell.warmup_buffers * sh.pipe_n);
        ++cell.warmup_buffers;
    }

    for (int r = 0; r < kProbeRounds; ++r) {
        const bool f11_first = (r & 1) != 0;
        for (const bool first : {true, false}) {
            const bool f11 = (first == f11_first);
            const double gpu_s = probe_run_buffer(ctx, pool, sh, ks, f11, xBuf, yBuf, sh.pipe_n, r * sh.pipe_n);
            (f11 ? cell.f11_run_us : cell.bf16_run_us).push_back(gpu_s / sh.pipe_n * 1e6);
        }
    }
    cell.bf16_us = compute_stats(cell.bf16_run_us).p50;
    cell.f11_us = compute_stats(cell.f11_run_us).p50;
    cell.speedup = cell.f11_us > 0 ? cell.bf16_us / cell.f11_us : 0.0;
    cell.timed = true;
    cell.thermal = thermal_state();
    printf("%-26s | %-7s tg %3d | exc %5.2f%% direct %5.1f%% | warm-up %6.1f ms | BF16 %8.1f us  F11 %8.1f us | %.2fx\n",
           cell.id.c_str(), cell.kernels.c_str(), cell.threads, cell.exc_pct, cell.direct_group_pct,
           cell.warmup_gpu_ms, cell.bf16_us, cell.f11_us, cell.speedup);
}

std::string probe_cell_json(const ProbeCell& c) {
    std::vector<JsonKV> kv = {
        {"id", json_escape(c.id)},
        {"axis", json_escape(c.axis)},
        {"shape", json_escape(c.shape)},
        {"label", json_escape(c.label)},
        {"kernels", json_escape(c.kernels)},
        {"threads_per_threadgroup", std::to_string(c.threads)},
        {"rows", std::to_string(c.rows)},
        {"k", std::to_string(c.k)},
        {"batch", std::to_string(c.batch)},
        {"dispatches_per_timed_run", std::to_string(c.pipe_n)},
        {"f11_exc_pct", json_num(c.exc_pct, 3)},
        {"direct_group_pct", json_num(c.direct_group_pct, 2)},
        {"warmup_ms_requested", json_num(c.warmup_ms, 1)},
    };
    if (c.compared) kv.push_back({"outputs_match", c.outputs_match ? "true" : "false"});
    kv.push_back({"timed", c.timed ? "true" : "false"});
    if (c.timed) {
        kv.push_back({"warmup_gpu_ms", json_num(c.warmup_gpu_ms, 3)});
        kv.push_back({"warmup_buffers", std::to_string(c.warmup_buffers)});
        kv.push_back({"bf16_p50_us", json_num(c.bf16_us, 2)});
        kv.push_back({"f11_p50_us", json_num(c.f11_us, 2)});
        kv.push_back({"speedup_vs_bf16", json_num(c.speedup, 3)});
        kv.push_back({"bf16_run_us", json_nums(c.bf16_run_us, 2)});
        kv.push_back({"f11_run_us", json_nums(c.f11_run_us, 2)});
        kv.push_back({"thermal_state_end", json_escape(c.thermal)});
    }
    return json_obj(kv, 8);
}

// Compiles phase0_probe_kernels.metal for one threadgroup size, with the math mode of the run.
ProbeKernels probe_compile(const MetalCtx& ctx, NSString* src, int simd_groups, const std::string& math_mode) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    MetalCtx unused;  // apply_math_mode also records what it set; the run's record is in ctx
    apply_math_mode(opts, math_mode, unused);
    opts.preprocessorMacros = @{@"STBL_PROBE_SG" : @(simd_groups)};
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "FATAL: the probe kernels do not compile for %d SIMD-groups: %s\n", simd_groups,
                err ? [[err localizedDescription] UTF8String] : "unknown");
        exit(1);
    }
    ProbeKernels ks;
    ks.name = "probe";
    ks.threads = 32 * simd_groups;
    ks.bf16 = make_pso(ctx.device, lib, @"probe_gemv_bf16_k");
    ks.f11 = make_pso(ctx.device, lib, @"probe_gemv_f11_k");
    auto check = [&ks](id<MTLComputePipelineState> pso) {
        // The kernels take a SIMD-group to be 32 threads, as the originals do.
        if ([pso threadExecutionWidth] != 32) {
            ks.skipped = "the device runs SIMD-groups of " + std::to_string([pso threadExecutionWidth]) + " threads, not 32";
        } else if ([pso maxTotalThreadsPerThreadgroup] < static_cast<NSUInteger>(ks.threads)) {
            ks.skipped = "the device allows " + std::to_string([pso maxTotalThreadsPerThreadgroup]) +
                         " threads in a threadgroup of this kernel";
        }
    };
    check(ks.bf16);
    check(ks.f11);
    return ks;
}

// Returns the suite's JSON. `ok` turns false when a probe kernel does not reproduce the suite's
// kernel; its cell is then reported and not timed.
std::string run_suite_gemv_probe(const MetalCtx& ctx, const RunOptions& opt, bool& ok) {
    printf("=== GEMV probe: warm-up, threadgroup size and exception density, one at a time ===\n");
    ok = true;
    const std::string thermal_start = thermal_state();

    const std::string probe_path = opt.kernels_dir + "/phase0_probe_kernels.metal";
    std::ifstream ifs(probe_path);
    if (!ifs) {
        fprintf(stderr, "FATAL: Unable to open the probe kernels file: %s\n", probe_path.c_str());
        exit(1);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];

    ProbeKernels phase0;
    phase0.bf16 = ctx.psoGemvBf16;
    phase0.f11 = ctx.psoGemvF11;
    std::vector<ProbeKernels> sizes;
    for (const int simd_groups : {1, 2, 4, 8}) sizes.push_back(probe_compile(ctx, src, simd_groups, opt.math_mode));

    const double warmups_ms[] = {0.0, 10.0, 50.0, kProbeWarmupMs};
    std::vector<ProbeCell> cells;
    bool fault_pending = (opt.fault == "probe");  // --inject-fault probe: the report of a kernel that differs

    for (const ProbeShape& sh : kProbeShapes) {
        if (!want_suite(opt.probe_shapes, sh.key)) continue;
        id<MTLBuffer> xBuf = [ctx.device newBufferWithLength:static_cast<size_t>(sh.batch) * sh.k * 4
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> yBuf = [ctx.device newBufferWithLength:static_cast<size_t>(sh.pipe_n) * sh.batch * sh.rows * 4
                                                     options:MTLResourceStorageModeShared];
        if (!xBuf || !yBuf) {
            fprintf(stderr, "FATAL: cannot allocate the probe's vectors for %s\n", sh.label);
            exit(1);
        }
        float* xp = static_cast<float*>([xBuf contents]);
        SplitMix64 rng(0x55551111ULL);
        for (size_t i = 0; i < static_cast<size_t>(sh.batch) * sh.k; ++i) xp[i] = static_cast<float>(rng.uniform01() * 2.0 - 1.0);
        const uint64_t seed = 0x77770000ULL + sh.rows * 13 + sh.k;  // the GEMV suite's pool of this shape

        {
            const EncodedPool pool = build_pool(ctx.device, sh.n_pool, sh.rows, sh.k, 0.015, seed, true);

            for (const double ms : warmups_ms) {
                char point[32];
                snprintf(point, sizeof(point), "%gms", ms);
                ProbeCell cell = probe_cell("warmup", point, sh, pool, phase0, ms);
                probe_time_cell(ctx, pool, sh, phase0, xBuf, yBuf, cell);
                cells.push_back(cell);
            }

            for (const ProbeKernels& ks : sizes) {
                ProbeCell cell = probe_cell("threadgroup", std::to_string(ks.threads), sh, pool, ks, kProbeWarmupMs);
                if (!ks.skipped.empty()) {
                    printf("%-26s | skipped: %s\n", cell.id.c_str(), ks.skipped.c_str());
                    cells.push_back(cell);
                    continue;
                }
                cell.compared = true;
                cell.outputs_match = probe_outputs_match(ctx, pool, sh, phase0, ks, xBuf) && !fault_pending;
                fault_pending = false;
                if (!cell.outputs_match) {
                    // A kernel that computes something else has no time worth comparing.
                    ok = false;
                    fprintf(stderr, "FAIL [%s] : the probe kernel's output differs from the original's\n", cell.id.c_str());
                } else {
                    probe_time_cell(ctx, pool, sh, ks, xBuf, yBuf, cell);
                }
                cells.push_back(cell);
            }

            ProbeCell cell = probe_cell("density", "1.5pct", sh, pool, phase0, kProbeWarmupMs);
            probe_time_cell(ctx, pool, sh, phase0, xBuf, yBuf, cell);
            cells.push_back(cell);
        }

        // The other densities, each on a pool of its own. The pool above is gone by now, so two
        // lm_head pools are never held at once.
        const bool full_sweep = (std::string(sh.key) == "gate_up");
        const std::vector<double> densities = full_sweep ? std::vector<double>{0.0, 0.005, 0.05, 0.10, 0.16}
                                                         : std::vector<double>{0.10};
        for (const double prob : densities) {
            const EncodedPool pool = build_pool(ctx.device, sh.n_pool, sh.rows, sh.k, prob, seed, true);
            char point[32];
            snprintf(point, sizeof(point), "%gpct", prob * 100.0);
            ProbeCell cell = probe_cell("density", point, sh, pool, phase0, kProbeWarmupMs);
            probe_time_cell(ctx, pool, sh, phase0, xBuf, yBuf, cell);
            cells.push_back(cell);
        }
    }
    printf("\n");

    std::vector<std::string> cell_json;
    for (const ProbeCell& c : cells) cell_json.push_back(probe_cell_json(c));
    std::vector<std::string> skipped;
    for (const ProbeKernels& ks : sizes) {
        if (ks.skipped.empty()) continue;
        skipped.push_back(json_obj({
            {"threads_per_threadgroup", std::to_string(ks.threads)},
            {"reason", json_escape(ks.skipped)},
        }, 8));
    }
    return json_obj({
        {"status", json_escape(ok ? "ok" : "failed")},
        {"kernel_file", json_escape("phase0_probe_kernels.metal")},
        {"kernel_sha256", json_escape(sha256_hex(ss.str()))},
        {"shapes", json_escape(opt.probe_shapes.empty() ? "all" : opt.probe_shapes)},
        {"rounds", std::to_string(kProbeRounds)},
        {"idle_before_cell_ms", json_num(kProbeIdleMs, 1)},
        {"order_in_cell", json_escape("BF16 and F11 command buffers alternate; the first kernel changes every round")},
        {"time_unit", json_escape("microseconds of GPU time per dispatch")},
        {"thermal_state_start", json_escape(thermal_start)},
        {"thermal_state_end", json_escape(thermal_state())},
        {"skipped_threadgroup_sizes", json_arr(skipped, 6)},
        {"cells", json_arr(cell_json, 6)},
    }, 4);
}

}  // namespace
