#include "models/qwen4_moe/metal/decode_weights.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "models/qwen4_moe/metal/f11_policy.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

static void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

static void check_policy(const Dispatcher &d) {
    MoeSublayerRequest req;
    F11Policy::selected(d).bind(req);
    check(req.gate_up_variant.decode == F11DecodeKind::kDec4Words && !req.gate_up_variant.stage_words &&
          req.down_variant.decode == F11DecodeKind::kDec4Bytes && !req.down_variant.stage_words,
          "GD not selected");
}

static void probe(Dispatcher &d, bool mock) {
    ComputeError err;
    constexpr uint32_t n = 8192, bytes = 2 * n;
    DeviceBuffer a, b;
    REQUIRE(d.alloc_shared(2 * bytes, a, err));
    REQUIRE(d.alloc_shared(2 * bytes, b, err));
    memset(a.contents(), 0, a.bytes());
    memset(b.contents(), 0xff, b.bytes());
    const auto encode = [&](CommandBatch &batch, const DeviceBuffer &src, const DeviceBuffer &dst,
                            uint32_t mask, uint32_t off = 0) {
        KernelBuffer args[] = {{&src, src.slice(off, bytes), false}, {&dst, dst.slice(off, bytes), true}};
        return d.encode_kernel(batch, "probe", "probe_xor", args, 2, &mask, sizeof(mask), {n / 128, 128}, err);
    };
    CommandBatch mixed, conflict, other;
    GemvTiming timing;
    REQUIRE(d.begin_batch(mixed, err));
    REQUIRE(encode(mixed, a, b, 0x3f80));
    REQUIRE(encode(mixed, a, b, 0x3f80, bytes));
    SwiGluView view{};
    view.inter = n;
    view.gate_up_bf16 = b.slice(0, 2 * bytes);
    view.mid_bf16 = a.slice(0, bytes);
    REQUIRE(d.encode_swiglu(mixed, view, {&b, &a}, err));
    REQUIRE(encode(mixed, a, b, 0x1234));
    REQUIRE(d.commit(mixed, err));
    REQUIRE(d.begin_batch(conflict, err));
    REQUIRE(encode(conflict, b, a, 0));
    check(!d.commit(conflict, err) && err.field == "in_flight", "missed cross-batch hazard");
    REQUIRE(d.wait(mixed, timing, err));
    for (uint32_t i = 0; i < n; ++i) {
        check(static_cast<uint16_t *>(a.contents())[i] == 0x3f3b, "wrong pinned SwiGLU result");
        check(static_cast<uint16_t *>(b.contents())[i] == (0x3f3b ^ 0x1234), "wrong auxiliary result");
    }
    REQUIRE(d.commit(conflict, err));
    REQUIRE(d.begin_batch(other, err));
    REQUIRE(encode(other, b, a, 0, bytes));
    REQUIRE(d.commit(other, err));
    REQUIRE(d.wait(other, timing, err));
    REQUIRE(d.wait(conflict, timing, err));

    for (int fault = 0; fault < 7; ++fault) {
        CommandBatch bad;
        REQUIRE(d.begin_batch(bad, err));
        REQUIRE(encode(bad, a, b, 0));
        KernelBuffer args[] = {{&a, a.slice(0, bytes), false}, {&b, b.slice(0, bytes), true}};
        uint32_t mask = 0;
        if (fault == 0) args[1].slice.offset_bytes = UINT64_MAX - 3;
        if (fault == 1) args[1] = {&a, a.slice(0, bytes), true};
        if (fault == 2) args[0].slice.buffer_id = b.id();
        check(!d.encode_kernel(bad, fault == 3 ? "missing" : "probe", fault == 4 ? "bad" : "probe_xor",
                               args, 2, fault == 5 ? nullptr : &mask, 4, {64, fault == 6 ? 0u : 128u}, err)
              && !d.commit(bad, err), "failed encode left a committable batch");
    }

    for (int count : {1, 16, 64}) {
        for (int repeat = mock ? -2 : -128; repeat < (mock ? 1 : 20); ++repeat) {
            CommandBatch batch;
            const auto start = std::chrono::steady_clock::now();
            REQUIRE(d.begin_batch(batch, err));
            for (int i = 0; i < count; ++i)
                REQUIRE(encode(batch, i % 2 ? b : a, i % 2 ? a : b, 1));
            const auto elapsed = std::chrono::steady_clock::now() - start;
            REQUIRE(d.commit(batch, err));
            REQUIRE(d.wait(batch, timing, err));
            if (!mock && repeat >= 0)
                std::cout << "floor " << count << " " << repeat << " "
                          << std::chrono::duration<double, std::micro>(elapsed).count()
                          << " " << timing.gpu_seconds * 1e6 << " " << timing.wall_seconds * 1e6 << "\n";
        }
    }
}

// Identical resident bytes, route IDs, pinned slots and dispatches on each side.
// Keep the probe out of the measured sublayer.
static std::vector<uint16_t> time_sublayer(Dispatcher &d, const weights::WeightStore &store, bool loaded, int run) {
    check_policy(d);
    ComputeError err;
    ExpertStreamConfig cfg;
    cfg.capacity = 16;
    cfg.sample_store = false;
    std::string why;
    std::unique_ptr<ExpertStream> stream;
    if (!ExpertStream::open(d, store, cfg, stream, why)) throw std::runtime_error(why);
    cache::ExpertKey keys[8];
    for (uint32_t i = 0; i < 8; ++i) keys[i] = {0, 0, i};
    cache::RouteLease lease;
    std::vector<ReadyExpertSlot> slots;
    if (!stream->cache().acquire(keys, 8, lease, why) ||
        stream->cache().wait(lease, 30000, why) != cache::WaitResult::kReady ||
        !stream->ready_slots(lease, slots, why)) throw std::runtime_error(why);

    MoeSublayerRequest req;
    F11Policy::selected(d).bind(req);
    req.slots = slots.data();
    req.slot_count = slots.size();
    for (int i = 0; i < 8; ++i) {
        req.expert_ids[i] = i;
        req.weights[i] = 0.125f;
    }
    LayerResidents host;
    LayerResidentOffsets layout;
    ReadyRouter router;
    ReadySharedExpert shared;
    DeviceBuffer resident, input, output, scratch;
    MoeSublayerLayout work;
    REQUIRE(load_layer_residents(store, 0, req.shape, host, err));
    REQUIRE(layer_resident_offsets(req.shape, layout, err));
    REQUIRE(d.alloc_shared(layout.total_bytes, resident, err));
    REQUIRE(copy_layer_residents(host, req.shape, static_cast<uint8_t *>(resident.contents()), resident.bytes(), err));
    REQUIRE(describe_layer_residents(resident, 0, req.shape, router, shared, err));
    REQUIRE(moe_sublayer_layout(req.shape, 0, work, err));
    REQUIRE(d.alloc_shared(work.total_bytes, scratch, err));
    REQUIRE(d.alloc_shared(4096, input, err));
    REQUIRE(d.alloc_shared(4096, output, err));
    std::fill_n(static_cast<uint16_t *>(input.contents()), 2048, 0x3f80);
    req.shared = &shared;
    req.input = &input;
    req.input_slice = input.slice(0, input.bytes());
    req.output = &output;
    req.output_slice = output.slice(0, output.bytes());
    req.scratch = &scratch;
    req.scratch_slice = scratch.slice(0, scratch.bytes());
    // Each new stream reads the exception list before the GPU runs again.
    // On the M5 Pro the first several dozen submissions still showed ramp-up.
    for (int i = -512; i < 200; ++i) {
        CommandBatch batch;
        MoeSublayerPlan plan;
        GemvTiming t;
        REQUIRE(d.begin_batch(batch, err));
        REQUIRE(encode_moe_sublayer(d, batch, req, plan, err));
        REQUIRE(d.commit(batch, err));
        if (!d.wait(batch, t, err)) {
            stream->cache().quarantine(lease);
            throw std::runtime_error(err.format());
        }
        if (i >= 0) std::cout << "sublayer " << loaded << " " << run << " " << i << " " << t.gpu_seconds * 1e6 << "\n";
    }
    stream->cache().release(lease);
    auto *y = static_cast<uint16_t *>(output.contents());
    return std::vector<uint16_t>(y, y + 2048);
}

static void check_stage(Dispatcher &d, const std::string &path) {
    weights::Error e;
    std::unique_ptr<weights::WeightStore> store;
    if (!weights::WeightStore::open(path, {path + ".f11", path + ".f11res"},
                                    weights::qwen4_moe_registry_spec(), store, e))
        throw std::runtime_error(e.format());
    ComputeError err;
    DeviceBuffer buffer;
    for (const DecodeTensor &t : std::vector<DecodeTensor>{
             {"mtp.fc.weight", WeightKind::kRaw, {16, 64}},
             {"model.language_model.layers.0.mlp.shared_expert.down_proj.weight", WeightKind::kResident, {8, 544}},
             {"model.language_model.layers.1.self_attn.o_proj.weight", WeightKind::kResident, {8, 512}},
             {"model.language_model.layers.1.ple.key_proj.weight", WeightKind::kResident, {16, 512}}}) {
        REQUIRE(stage_resident(d, *store, t, buffer, err));
        weights::SourceTensorDescriptor src;
        check(store->locate_source(t.name, src, e), "missing source");
        std::vector<uint8_t> raw(src.source_range.length);
        check(store->read_into(src.source_range, raw.data(), raw.size(), e), "source read");
        check(buffer.bytes() == raw.size() && !memcmp(buffer.contents(), raw.data(), raw.size()), "staging mismatch");
    }
    const auto id = buffer.id();
    DecodeTensor bad{"model.language_model.embed_tokens.weight", WeightKind::kRaw, {32, 16}};
    check(!stage_resident(d, *store, bad, buffer, err) && err.field == "source_shape", "transposed tensor");
    bad.shape = {16, 32};
    check(!stage_resident(d, *store, bad, buffer, err) && err.field == "nonfinite", "nonfinite source");
    check(id == buffer.id(), "failed load replaced previous matrix");
    std::cout << "PASS staging\n";
}

int main(int argc, char **argv) try {
    if (argc == 5 && std::string(argv[3]) == "--fixture") {
        ComputeError err;
        std::unique_ptr<Dispatcher> d;
        REQUIRE(Dispatcher::create(argv[1], "", d, err));
        check_stage(*d, argv[4]);
        return 0;
    }
    check(argc == 4, "expected kernels path, probe path and checkpoint or --mock");
    const std::string path = argv[3];
    const bool mock = path == "--mock";
    std::unique_ptr<weights::WeightStore> store;
    if (!mock) {
        weights::Error e;
        if (!weights::WeightStore::open(path, {path + ".f11", path + ".f11res"},
                                        weights::qwen4_moe_production_spec(), store, e))
            throw std::runtime_error(e.format());
    }
    ComputeError err;
    std::vector<uint16_t> baseline;
    for (int run = 0; run < (mock ? 1 : 4); ++run) {
        std::unique_ptr<Dispatcher> d;
        REQUIRE(Dispatcher::create(argv[1], "", d, err));
        if (!mock) check_policy(*d);
        if (!run && !mock) {
            DecodeWeights all;
            REQUIRE(stage_decode_weights(*d, *store, all, err));
            check(all.resident.size() == 890 && all.ngrams.size() == 128, "incomplete staging");
            std::cout << "staged " << all.resident.size() << " " << all.ngrams.size() << "\n";
        }
        bool loaded = mock || run == 1 || run == 2;
        if (loaded) {
            auto pin = d->compiler_settings().kernel_sha256;
            REQUIRE(d->load_library("probe", argv[2], err));
            auto hash = d->library_sha256("probe");
            check(hash == sha256_hex(slurp(argv[2])) && d->compiler_settings().kernel_sha256 == pin,
                  "wrong auxiliary or pinned hash");
            check(!d->load_library("probe", argv[2], err) && d->library_sha256("probe") == hash,
                  "library replaced");
            std::cout << "probe " << hash << "\n";
            if (!mock) check_policy(*d);
            if (mock || run == 1) probe(*d, mock);
        }
        if (!mock) {
            auto out = time_sublayer(*d, *store, loaded, run);
            if (!run) baseline = out;
            check(out == baseline, "sublayer output changed");
        }
    }
    std::cout << (mock ? "PASS CPU mock\n" : "PASS Metal GD\n");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
