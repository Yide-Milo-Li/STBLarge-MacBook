// Phase 2.3 kernel benchmark: every F11 GEMV kernel variant and the BF16 GEMV on real Qwen4
// expert weights, separately for gate/up (1024 x 2048) and down (2048 x 512).
//
// A sample is one command buffer of eight projections on eight distinct slots, the shape of a
// routed MoE step. Kernels take turns sample by sample, on the same slots, input and output
// kind. Before any timing, every variant must reproduce the BF16 kernel bit for bit on every
// loaded slot and report the exception path its row records predict; a variant that does not
// is not timed as a candidate and fails the run.
//
// Everything Metal goes through stbl::metal::compute::Dispatcher. Disk reads, validation,
// pipeline compilation and buffer staging happen before the timed section.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "core/f11_format.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/types.h"
#include "metal/compute/validate.h"
#include "metal/weights/catalog.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "report.h"

namespace {

using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::weights;
using namespace stbl::models::qwen4_moe::metal;

constexpr size_t kBatch = 8;  // projections per command buffer

struct Series {
    std::vector<double> us;  // one value per sample, microseconds per command buffer

    double quantile(double q) const {
        if (us.empty()) return 0.0;
        std::vector<double> v = us;
        std::sort(v.begin(), v.end());
        const double pos = q * static_cast<double>(v.size() - 1);
        const size_t lo = static_cast<size_t>(pos);
        const size_t hi = std::min(lo + 1, v.size() - 1);
        return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
    }
    double mean() const {
        double s = 0.0;
        for (double x : us) s += x;
        return us.empty() ? 0.0 : s / static_cast<double>(us.size());
    }
    double min() const { return us.empty() ? 0.0 : *std::min_element(us.begin(), us.end()); }
};

// One kernel on one projection shape.
struct KernelCase {
    std::string name;
    bool is_bf16 = false;
    F11GemvVariant variant;
    // Exactness gate over all loaded slots (F11 kernels only).
    bool eligible = true;
    uint64_t f32_diffs = 0;
    uint64_t bf16_diffs = 0;
    uint64_t path_mismatches = 0;
    uint64_t groups = 0;
    uint64_t gpu_direct_groups = 0;
    uint32_t max_words = 0;
    Series gpu;
    Series wall;
};

struct ShapeBench {
    std::string name;
    uint32_t projection = 0;
    int32_t rows = 0;
    int32_t k = 0;
    uint64_t packed_bytes = 0;     // per projection
    uint64_t exception_bytes = 0;  // over the loaded slots
    std::vector<KernelCase> kernels;
};

std::string series_json(const Series &s) {
    std::string js = "{\"p50\": " + json_f64_sci(s.quantile(0.5)) + ", \"p95\": " + json_f64_sci(s.quantile(0.95)) +
                     ", \"min\": " + json_f64_sci(s.min()) + ", \"mean\": " + json_f64_sci(s.mean()) + ", \"samples\": [";
    for (size_t i = 0; i < s.us.size(); ++i) js += (i ? ", " : "") + json_f64_sci(s.us[i]);
    return js + "]}";
}

}  // namespace

int main(int argc, char **argv) {
    stbl::metal::BenchmarkLock benchmark_lock;
    if (!benchmark_lock.acquire()) return 75;
    std::string ckpt, f11, f11res, kernels_path = "kernels.metal", json_path, runs_dir;
    uint64_t seed = 1;
    uint32_t run = 1, slots_n = 128, samples = 40;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ckpt") == 0 && i + 1 < argc) ckpt = argv[++i];
        else if (strcmp(argv[i], "--f11") == 0 && i + 1 < argc) f11 = argv[++i];
        else if (strcmp(argv[i], "--f11res") == 0 && i + 1 < argc) f11res = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else if (strcmp(argv[i], "--runs-dir") == 0 && i + 1 < argc) runs_dir = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--run") == 0 && i + 1 < argc) run = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc) slots_n = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) samples = static_cast<uint32_t>(strtoul(argv[++i], nullptr, 10));
    }

    RunHeader header;
    header.kind = "f11_variant_benchmark";
    header.run_id = make_run_id();
    header.started_utc = utc_now_iso();
    header.mode = "run" + std::to_string(run);
    header.seed = seed;
#ifdef STBL_REPO_REVISION
    header.repo_revision = STBL_REPO_REVISION;
#else
    header.repo_revision = "unknown";
#endif
    const std::string report_name = "phase2-bench-run" + std::to_string(run) + ".json";

    PathRedactor redact;
    redact.add(ckpt, "<ckpt>");
    redact.add(f11, "<f11>");
    redact.add(f11res, "<f11res>");
    redact.add(kernels_path, "<kernels>");
    redact.add(json_path, "<json>");
    redact.add(runs_dir, "<runs-dir>");
    if (const char *home = getenv("HOME")) redact.add(home, "<home>");

    auto fail_run = [&](const char *stage, const std::string &field, const std::string &message, int code) -> int {
        fprintf(stderr, "FAIL [%s]: %s\n", stage, message.c_str());
        write_failure_report(header, json_path, runs_dir, report_name, stage, field, redact.apply(message));
        return code;
    };

    if (ckpt.empty() || f11.empty() || f11res.empty()) {
        return fail_run("usage", "",
                        "usage: phase2_bench --ckpt DIR --f11 DIR --f11res DIR [--run N] [--slots N] [--samples N]", 2);
    }
    if (slots_n < kBatch || (slots_n % kBatch) != 0 || samples < 2) {
        return fail_run("usage", "slots", "--slots must be a multiple of 8 (at least 8) and --samples at least 2", 2);
    }

    std::unique_ptr<Dispatcher> disp;
    ComputeError cerr;
    if (!Dispatcher::create(kernels_path, "", disp, cerr) || !disp) {
        return fail_run("dispatcher_create", cerr.field, "Dispatcher::create failed: " + cerr.format(), 1);
    }

    std::unique_ptr<WeightStore> store;
    Error werr;
    const ExpectedSpec spec = qwen4_moe_production_spec();
    if (!WeightStore::open(ckpt, StorePaths{f11, f11res}, spec, store, werr, &header.checkpoint) || !store) {
        return fail_run("weight_store_open", werr.field, "WeightStore::open failed: " + werr.format(), 1);
    }
    const auto &es = store->catalog().expert_store;
    uint32_t main_layers = 0;
    for (const auto &grp : es.groups) {
        if (grp.group == ExpertGroup::kMain) main_layers = grp.layer_count;
    }
    if (main_layers == 0 || es.experts == 0 ||
        static_cast<uint64_t>(slots_n) > static_cast<uint64_t>(main_layers) * es.experts) {
        return fail_run("expert_store", "slots", "not enough main expert slots for --slots", 1);
    }

    // The whole exception list plus f11::kSlack, bound as the global list like production.
    ExpertDescriptor probe;
    if (!store->locate_expert(ExpertGroup::kMain, 0, 0, probe, werr)) {
        return fail_run("locate_expert", werr.field, "locate_expert probe failed: " + werr.format(), 1);
    }
    DeviceBuffer exc_buf;
    const uint64_t exc_bytes = es.esc_total + f11::kSlack;
    if (!disp->alloc_shared(exc_bytes, exc_buf, cerr)) {
        return fail_run("alloc", cerr.field, "allocating the exception list failed: " + cerr.format(), 1);
    }
    memset(exc_buf.contents(), 0, exc_bytes);
    if (!store->read_into(ByteRange{probe.combined_exception_range.file_id, 0ull, es.esc_total},
                          static_cast<uint8_t *>(exc_buf.contents()), es.esc_total, werr)) {
        return fail_run("read_exceptions", werr.field, "reading the exception list failed: " + werr.format(), 1);
    }

    // Slots spread over layers and experts; consecutive slots of a sample never share a layer.
    ShapeBench shapes[2];
    shapes[0].name = "gate_up";
    shapes[0].projection = 0;
    shapes[1].name = "down";
    shapes[1].projection = 1;

    DeviceBuffer slots_buf, bf16_buf[2], x_buf[2], y16_ref[2], y32_ref[2], y16_out[2], y32_out[2], path_buf[2], batch_out[2];
    std::vector<ExpertDescriptor> descs(slots_n);
    std::vector<std::vector<uint32_t>> group_words[2];  // per shape, per slot: words under the global list
    if (!disp->alloc_shared(static_cast<uint64_t>(slots_n) * kQwen4SlotBytes, slots_buf, cerr)) {
        return fail_run("alloc", cerr.field, "allocating packed slots failed: " + cerr.format(), 1);
    }
    for (uint32_t i = 0; i < slots_n; ++i) {
        const uint32_t layer = static_cast<uint32_t>((i * 7ull + seed) % main_layers);
        const uint32_t expert = static_cast<uint32_t>((i * 37ull + seed * 11ull) % es.experts);
        ValidatedExpertSlot slot;
        if (!load_and_validate_expert_slot(*store, ExpertGroup::kMain, layer, expert, kQwen4SlotBytes,
                                           /*require_finite_weights=*/true, slot, cerr)) {
            return fail_run("load_expert_slot", cerr.field,
                            "main L" + std::to_string(layer) + " E" + std::to_string(expert) + ": " + cerr.format(), 1);
        }
        descs[i] = slot.desc;
        const uint64_t slot_off = static_cast<uint64_t>(i) * kQwen4SlotBytes;
        memcpy(static_cast<uint8_t *>(slots_buf.contents()) + slot_off, slot.slot_packed.data(), kQwen4SlotBytes);
        for (int sh = 0; sh < 2; ++sh) {
            const auto &p = slot.desc.projections[shapes[sh].projection];
            if (i == 0) {
                shapes[sh].rows = p.rows;
                shapes[sh].k = p.k;
                shapes[sh].packed_bytes = p.packed_bytes;
                const uint64_t rows_u = static_cast<uint64_t>(p.rows);
                if (!disp->alloc_shared(static_cast<uint64_t>(slots_n) * p.raw_bf16_bytes, bf16_buf[sh], cerr) ||
                    !disp->alloc_shared(static_cast<uint64_t>(p.k) * 2ull, x_buf[sh], cerr) ||
                    !disp->alloc_shared(rows_u * 2ull, y16_ref[sh], cerr) ||
                    !disp->alloc_shared(rows_u * 4ull, y32_ref[sh], cerr) ||
                    !disp->alloc_shared(rows_u * 2ull, y16_out[sh], cerr) ||
                    !disp->alloc_shared(rows_u * 4ull, y32_out[sh], cerr) ||
                    !disp->alloc_shared(rows_u, path_buf[sh], cerr) ||
                    !disp->alloc_shared(kBatch * rows_u * 2ull, batch_out[sh], cerr)) {
                    return fail_run("alloc", cerr.field, "allocating benchmark buffers failed: " + cerr.format(), 1);
                }
                const auto x = make_dense_bf16_vec(static_cast<size_t>(p.k), seed + 101ull + sh, 1.0f);
                memcpy(x_buf[sh].contents(), x.data(), x.size() * 2ull);
            }
            if (p.rows != shapes[sh].rows || p.k != shapes[sh].k) {
                return fail_run("shape", "", "projection shapes differ between slots", 1);
            }
            memcpy(static_cast<uint8_t *>(bf16_buf[sh].contents()) + static_cast<uint64_t>(i) * p.raw_bf16_bytes,
                   slot.source_bf16[shapes[sh].projection].data(), p.raw_bf16_bytes);
            const F11KBinding binding{slot_off + p.relative_offset, p.rows, p.k,
                                      p.exception_range.offset, p.exception_range.length};
            if (!disp->bind_f11_k_block(slots_buf, binding, cerr)) {
                return fail_run("bind", cerr.field, "binding a packed block failed: " + cerr.format(), 1);
            }
            std::vector<uint32_t> words;
            const uint8_t *records = slot.slot_packed.data() + p.relative_offset + f11::dense_bytes_k(p.rows, p.k);
            if (!f11_k_group_stage_words(records, p.rows, 0ull, words, cerr)) {
                return fail_run("stage_words", cerr.field, cerr.format(), 1);
            }
            group_words[sh].push_back(std::move(words));
            shapes[sh].exception_bytes += p.exception_range.length;
        }
    }

    // Views of slot i for one shape. Timing writes BF16 only, the output a sublayer consumes.
    const auto bf16_view = [&](int sh, uint32_t i, const BufferSlice &o16, const BufferSlice &o32, uint32_t flags) {
        const auto &p = descs[i].projections[shapes[sh].projection];
        ProjectionView v;
        v.expert_id = descs[i].expert;
        v.physical_slot = i;
        v.rows = p.rows;
        v.k = p.k;
        v.layout = WeightLayout::kBf16RowMajor;
        v.weights = bf16_buf[sh].slice(static_cast<uint64_t>(i) * p.raw_bf16_bytes, p.raw_bf16_bytes);
        v.input = x_buf[sh].slice(0, static_cast<uint64_t>(p.k) * 2ull);
        v.output_bf16 = o16;
        v.output_f32 = o32;
        v.output_flags = flags;
        return v;
    };
    const auto f11_view = [&](int sh, uint32_t i, const BufferSlice &o16, const BufferSlice &o32, uint32_t flags) {
        const auto &p = descs[i].projections[shapes[sh].projection];
        ProjectionView v = bf16_view(sh, i, o16, o32, flags);
        v.layout = WeightLayout::kF11K;
        v.weights = slots_buf.slice(static_cast<uint64_t>(i) * kQwen4SlotBytes + p.relative_offset, p.packed_bytes);
        v.exception_mode = ExceptionBindingMode::kGlobalList;
        v.exceptions = exc_buf.slice(0, exc_bytes);
        v.exception_base = p.exception_range.offset;
        v.exception_length = p.exception_range.length;
        return v;
    };

    for (int sh = 0; sh < 2; ++sh) {
        KernelCase bf16;
        bf16.name = "bf16";
        bf16.is_bf16 = true;
        shapes[sh].kernels.push_back(bf16);
        for (F11DecodeKind decode : kF11DecodeKinds) {
            for (uint32_t stage_words : kF11StageWordChoices) {
                KernelCase kc;
                kc.variant = F11GemvVariant{decode, stage_words};
                kc.name = f11_gemv_variant_name(kc.variant);
                shapes[sh].kernels.push_back(kc);
            }
        }
    }

    // Exactness gate: every F11 variant on every loaded slot against the BF16 kernel.
    bool all_eligible = true;
    for (int sh = 0; sh < 2; ++sh) {
        const uint64_t rows_u = static_cast<uint64_t>(shapes[sh].rows);
        const BufferSlice r16 = y16_ref[sh].slice(0, rows_u * 2ull), r32 = y32_ref[sh].slice(0, rows_u * 4ull);
        const BufferSlice o16 = y16_out[sh].slice(0, rows_u * 2ull), o32 = y32_out[sh].slice(0, rows_u * 4ull);
        const PathStatsTarget stats{&path_buf[sh], path_buf[sh].slice(0, rows_u)};
        for (uint32_t i = 0; i < slots_n; ++i) {
            const ProjectionView ref_v = bf16_view(sh, i, r16, r32, kOutputBf16 | kOutputF32);
            if (!disp->run_gemv(ref_v, {&bf16_buf[sh], nullptr, &x_buf[sh], &y16_ref[sh], &y32_ref[sh]}, cerr)) {
                return fail_run("gate_bf16", cerr.field, cerr.format(), 1);
            }
            const ProjectionView f_v = f11_view(sh, i, o16, o32, kOutputBf16 | kOutputF32);
            for (auto &kc : shapes[sh].kernels) {
                if (kc.is_bf16) continue;
                memset(y16_out[sh].contents(), 0xFF, rows_u * 2ull);
                memset(y32_out[sh].contents(), 0xFF, rows_u * 4ull);
                memset(path_buf[sh].contents(), 0xFF, rows_u);
                if (!disp->run_gemv_f11(f_v, {&slots_buf, &exc_buf, &x_buf[sh], &y16_out[sh], &y32_out[sh]},
                                        kc.variant, &stats, cerr)) {
                    return fail_run("gate_f11", cerr.field, kc.name + ": " + cerr.format(), 1);
                }
                const auto *a32 = static_cast<const uint32_t *>(y32_ref[sh].contents());
                const auto *b32 = static_cast<const uint32_t *>(y32_out[sh].contents());
                const auto *a16 = static_cast<const uint16_t *>(y16_ref[sh].contents());
                const auto *b16 = static_cast<const uint16_t *>(y16_out[sh].contents());
                for (uint64_t r = 0; r < rows_u; ++r) {
                    kc.f32_diffs += (a32[r] != b32[r]) ? 1u : 0u;
                    kc.bf16_diffs += (a16[r] != b16[r]) ? 1u : 0u;
                }
                const F11PathCheck pc = check_f11_k_path_words(group_words[sh][i], kc.variant.stage_words,
                                                               static_cast<const uint32_t *>(path_buf[sh].contents()));
                kc.path_mismatches += pc.mismatches;
                kc.groups += pc.groups;
                kc.gpu_direct_groups += pc.gpu_direct;
                kc.max_words = std::max(kc.max_words, pc.max_words);
            }
        }
        for (auto &kc : shapes[sh].kernels) {
            kc.eligible = (kc.f32_diffs == 0 && kc.bf16_diffs == 0 && kc.path_mismatches == 0);
            if (!kc.eligible) {
                all_eligible = false;
                fprintf(stderr, "INELIGIBLE: %s %s f32_diffs=%llu bf16_diffs=%llu path_mismatches=%llu\n",
                        shapes[sh].name.c_str(), kc.name.c_str(), (unsigned long long)kc.f32_diffs,
                        (unsigned long long)kc.bf16_diffs, (unsigned long long)kc.path_mismatches);
            }
        }
    }

    // Timing. Sample s uses slots 8 s .. 8 s + 7 (mod the loaded slots) for every kernel, and
    // starts the kernel order one position later than the sample before it.
    for (int sh = 0; sh < 2; ++sh) {
        const uint64_t rows_u = static_cast<uint64_t>(shapes[sh].rows);
        auto &kernels = shapes[sh].kernels;
        const auto time_batch = [&](KernelCase &kc, uint32_t first_slot, GemvTiming &t) -> bool {
            ProjectionView views[kBatch];
            ProjectionBuffers bufs[kBatch];
            for (size_t b = 0; b < kBatch; ++b) {
                const uint32_t slot = (first_slot + static_cast<uint32_t>(b)) % slots_n;
                const BufferSlice o16 = batch_out[sh].slice(b * rows_u * 2ull, rows_u * 2ull);
                if (kc.is_bf16) {
                    views[b] = bf16_view(sh, slot, o16, BufferSlice{}, kOutputBf16);
                    bufs[b] = ProjectionBuffers{&bf16_buf[sh], nullptr, &x_buf[sh], &batch_out[sh], nullptr};
                } else {
                    views[b] = f11_view(sh, slot, o16, BufferSlice{}, kOutputBf16);
                    bufs[b] = ProjectionBuffers{&slots_buf, &exc_buf, &x_buf[sh], &batch_out[sh], nullptr};
                }
            }
            return disp->time_gemv_batch(views, bufs, kBatch, kc.variant, t, cerr);
        };

        // Warm up every kernel for at least 50 ms of wall time and at least 4 batches.
        for (auto &kc : kernels) {
            const auto t0 = std::chrono::steady_clock::now();
            uint32_t n = 0;
            while (n < 4 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.05) {
                GemvTiming t;
                if (!time_batch(kc, (n * kBatch) % slots_n, t)) {
                    return fail_run("warmup", cerr.field, kc.name + ": " + cerr.format(), 1);
                }
                ++n;
            }
        }
        for (uint32_t s = 0; s < samples; ++s) {
            for (size_t o = 0; o < kernels.size(); ++o) {
                KernelCase &kc = kernels[(o + s) % kernels.size()];
                GemvTiming t;
                if (!time_batch(kc, (s * static_cast<uint32_t>(kBatch)) % slots_n, t)) {
                    return fail_run("timing", cerr.field, kc.name + ": " + cerr.format(), 1);
                }
                kc.gpu.us.push_back(t.gpu_seconds * 1e6);
                kc.wall.us.push_back(t.wall_seconds * 1e6);
            }
        }
    }

    const auto &caps = disp->device_caps();
    const auto &settings = disp->compiler_settings();
    const std::string control_name = f11_gemv_variant_name(kF11ControlVariant);

    // The fields after the header, "error" and "report_write", which persist_run_report writes.
    std::ostringstream js;
    js << "  \"run\": " << run << ",\n";
    js << "  \"expert_tag\": " << json_escape(es.tag) << ",\n";
    js << "  \"kernel_sha256\": " << json_escape(settings.kernel_sha256) << ",\n";
    js << "  \"device\": {\"name\": " << json_escape(caps.name)
       << ", \"thread_execution_width\": " << caps.thread_execution_width
       << ", \"has_unified_memory\": " << (caps.has_unified_memory ? "true" : "false") << "},\n";
    js << "  \"compiler_settings\": {\"language_version\": " << json_escape(settings.language_version)
       << ", \"math_mode\": " << json_escape(settings.math_mode)
       << ", \"math_floating_point_functions\": " << json_escape(settings.math_floating_point_functions)
       << ", \"fast_math_enabled\": " << (settings.fast_math_enabled ? "true" : "false") << "},\n";
    js << "  \"workload\": {\"weights\": \"real main expert slots, global exception list\""
       << ", \"slots\": " << slots_n << ", \"projections_per_command_buffer\": " << kBatch
       << ", \"samples\": " << samples << ", \"timed_output\": \"bf16\", \"time_unit\": \"us per command buffer\"},\n";
    js << "  \"control_variant\": " << json_escape(control_name) << ",\n";
    js << "  \"shapes\": [\n";
    for (int sh = 0; sh < 2; ++sh) {
        const auto &sb = shapes[sh];
        double bf16_p50 = 0.0, control_p50 = 0.0;
        for (const auto &kc : sb.kernels) {
            if (kc.is_bf16) bf16_p50 = kc.gpu.quantile(0.5);
            if (!kc.is_bf16 && kc.name == control_name) control_p50 = kc.gpu.quantile(0.5);
        }
        printf("%s [%dx%d], %u slots, %llu packed bytes per projection, exception rate %.4f%%\n",
               sb.name.c_str(), sb.rows, sb.k, slots_n, (unsigned long long)sb.packed_bytes,
               100.0 * static_cast<double>(sb.exception_bytes) /
                   (static_cast<double>(slots_n) * static_cast<double>(sb.rows) * static_cast<double>(sb.k)));
        printf("  %-12s %10s %10s %10s %9s %9s %12s  %s\n", "kernel", "gpu_p50", "gpu_p95", "wall_p50",
               "bf16/x", "ctrl/x", "direct/groups", "exact");
        js << "    {\"name\": " << json_escape(sb.name) << ", \"projection\": " << sb.projection
           << ", \"rows\": " << sb.rows << ", \"k\": " << sb.k << ", \"packed_bytes\": " << sb.packed_bytes
           << ", \"distinct_packed_bytes\": " << static_cast<uint64_t>(slots_n) * sb.packed_bytes
           << ", \"exception_bytes\": " << sb.exception_bytes << ", \"kernels\": [\n";
        for (size_t ki = 0; ki < sb.kernels.size(); ++ki) {
            const auto &kc = sb.kernels[ki];
            const double p50 = kc.gpu.quantile(0.5);
            const double vs_bf16 = p50 > 0.0 ? bf16_p50 / p50 : 0.0;
            const double vs_control = p50 > 0.0 ? control_p50 / p50 : 0.0;
            printf("  %-12s %10.2f %10.2f %10.2f %9.3f %9.3f %6llu/%-6llu %s\n", kc.name.c_str(), p50,
                   kc.gpu.quantile(0.95), kc.wall.quantile(0.5), vs_bf16, vs_control,
                   (unsigned long long)kc.gpu_direct_groups, (unsigned long long)kc.groups,
                   kc.is_bf16 ? "-" : (kc.eligible ? "yes" : "NO"));
            js << "      {\"name\": " << json_escape(kc.name) << ", \"layout\": " << (kc.is_bf16 ? "\"bf16\"" : "\"f11_k\"");
            if (!kc.is_bf16) {
                js << ", \"decode\": " << json_escape(f11_decode_kind_name(kc.variant.decode))
                   << ", \"stage_words\": " << kc.variant.stage_words
                   << ", \"eligible\": " << (kc.eligible ? "true" : "false")
                   << ", \"f32_diffs\": " << kc.f32_diffs << ", \"bf16_diffs\": " << kc.bf16_diffs
                   << ", \"path_mismatches\": " << kc.path_mismatches << ", \"groups\": " << kc.groups
                   << ", \"gpu_direct_groups\": " << kc.gpu_direct_groups << ", \"max_words\": " << kc.max_words;
            }
            js << ", \"bf16_p50_over_p50\": " << json_f64_sci(vs_bf16)
               << ", \"control_p50_over_p50\": " << json_f64_sci(vs_control)
               << ", \"gpu_us\": " << series_json(kc.gpu) << ", \"wall_us\": " << series_json(kc.wall) << "}"
               << (ki + 1 < sb.kernels.size() ? "," : "") << "\n";
        }
        js << "    ]}" << (sh == 0 ? "," : "") << "\n";
    }
    js << "  ]\n";
    if (!persist_run_report(header, json_path, runs_dir, report_name, all_eligible, "null",
                            [&](bool) { return js.str(); })) {
        return 1;
    }
    if (!all_eligible) {
        fprintf(stderr, "phase2_bench run %u: FAILED (a kernel variant changed arithmetic or took an unpredicted path)\n", run);
        return 1;
    }
    printf("phase2_bench run %u: PASS (%u slots, %u samples per kernel, every variant exact)\n", run, slots_n, samples);
    return 0;
}
