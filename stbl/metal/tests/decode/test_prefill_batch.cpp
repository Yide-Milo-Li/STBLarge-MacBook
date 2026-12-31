// Exercise every routed submission width without relying on a checkpoint's route distribution.
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "models/qwen4_moe/metal/prefill_retention.h"
#include "models/qwen4_moe/metal/prefill_storage.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

constexpr auto shape = kQwen4RoutedShape;
constexpr size_t width = kForwardWidth * shape.top_k;
constexpr uint64_t vec = 2 * shape.hidden, mid = 2 * shape.inter, gu = mid * 2;
constexpr uint64_t start = 48, scratch = width * (gu + mid), bytes = start + scratch + 16;

void check_storage() {
    ModelShape model;
    model.hidden = shape.hidden;
    model.inter = shape.inter;
    model.experts = shape.num_experts;
    model.top_k = shape.top_k;
    model.streams = 4;
    auto single = shape;
    single.top_k = 1;
    RoutedScratchLayout rank;
    ComputeError err;
    if (!routed_scratch_layout(single, kRoutedTraceNone, rank, err)) throw std::runtime_error(err.format());
    constexpr uint64_t budget = 64ull << 20;
    const auto control = prefill_storage(model, rank, 4096, budget, false);
    const auto packed = prefill_storage(model, rank, 4096, budget, true);
    require(control.capacity == 776 && packed.capacity == 1080 && packed.workspace_bytes == 192 * 1024 &&
            packed.rank_stride == vec && !packed.down_offset && (control.rank_stride - packed.rank_stride) * shape.top_k == 24576,
            "unexpected Qwen4 span capacity or scratch cost");
    stbl::metal::cache::CacheConfig cfg;
    cfg.layers = 40;
    cfg.experts = shape.num_experts;
    cfg.capacity = 2898;
    require(PrefillRetention::bytes(cfg) == 93512, "main retention charge");
    cfg.mtp_layers = 1;
    const auto extra = PrefillRetention::bytes(cfg);
    require(extra == 95560 &&
            prefill_storage(model, rank, 4096, budget - extra, false).capacity == control.capacity &&
            prefill_storage(model, rank, 4096, budget - extra, true).capacity == packed.capacity,
            "retention tables should fit both Qwen4 schedules without changing their spans");
    // A partial scratch allowance can leave room for this span but not a full key-space order.
    constexpr uint64_t room = 67016582;
    const auto retained = [&] {
        return prefill_storage(model, rank, 65536, room - PrefillRetention::bytes(cfg), false).capacity;
    };
    require(retained() == control.capacity, "retention lost a full span");
    cfg.capacity = 5719;
    require(retained() == control.capacity, "last fitting slot");
    ++cfg.capacity;
    require(retained() == control.capacity - kForwardWidth, "one slot crossed the span boundary");
    cfg.capacity = 2900;
    constexpr uint64_t reduced = 66230126;
    const auto plain = prefill_storage(model, rank, 65280, reduced, false);
    const auto history = PrefillRetention::bytes(cfg);
    const auto manual = plan_prefill_storage(model, rank, 65280, reduced, false, false, history);
    require(plain.capacity == 768 && manual.capacity == 760 && !manual.output_overlap, "fixed span control changed");
    const auto check_auto = [&](uint64_t limit, uint32_t expected, bool reuse) {
        const auto keep = plan_prefill_storage(model, rank, 65280, limit, false, true, history);
        const auto original = plan_prefill_storage(model, rank, 65280, limit, false, true, 0);
        const auto bytes = prefill_storage(model, rank, expected, UINT64_MAX, false).max_bytes;
        require(original.capacity == expected && keep.capacity == expected && keep.max_bytes <= limit &&
                keep.output_overlap == (reuse ? kPrefillReduceRows * vec : 0) &&
                bytes + history + width * sizeof(PrefillJob) - keep.output_overlap <= limit,
                "unpacked history and jobs must fit without losing a tile");
    };
    check_auto(reduced, 768, true);
    check_auto(room, 776, true);
    check_auto(budget, 776, false);
    for (uint32_t n : {9u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 512u, 768u}) {
        const auto tight = prefill_storage(model, rank, n, UINT64_MAX, false).max_bytes;
        const auto keep = plan_prefill_storage(model, rank, n, tight, false, true, history);
        require((keep.capacity == n) == (n >= 2 * kPrefillReduceRows) &&
                bool(keep.output_overlap) == (n >= 2 * kPrefillReduceRows), "overlap used before the first batch retired");
        const auto large = plan_prefill_storage(model, rank, n, tight, false, true, vec * kPrefillReduceRows);
        require(!large.output_overlap && large.capacity < n, "oversized history exceeded reclaimed space");
        require(!plan_prefill_storage(model, rank, n, tight, true, true, history).output_overlap, "packed jobs overlapped");
    }
    require(prefill_storage(model, rank, 65, 3ull << 20, false).capacity == 32 &&
            prefill_storage(model, rank, 65, (3ull << 20) - extra, false).capacity == 32,
            "multi-span retention check needs two full spans and a tail");
    const auto full = prefill_storage(model, rank, 4096, 16ull << 30, false);
    require(control.max_bytes == budget && packed.max_bytes == budget && full.max_bytes < (1ull << 29) &&
            prefill_storage(model, rank, 4096, full.max_bytes, false).capacity == 4096 &&
            prefill_storage(model, rank, 4096, full.max_bytes - 1, false).capacity < 4096 &&
            !prefill_storage(model, rank, 8, budget, false).max_bytes,
            "cache budget must use at most one full context of layer prefill storage");
    // Count the host and device allocations independently at an odd tail.
    const auto charge = [](uint64_t n) {
        const auto aligned = [](uint64_t bytes) { return (bytes + 15) & ~15ull; };
        const auto device = n * (7 + shape.top_k) * vec + 2 * aligned(8 * n) + scratch;
        return device + n * (sizeof(RouteSelection) + shape.top_k * sizeof(ForwardExpert::Pair)) +
               shape.num_experts * (sizeof(reference::prefill::Group) + sizeof(reference::PrefillSlot)) +
               width * sizeof(PrefillJob);
    };
    for (uint32_t n : {9u, 16u, 17u, 63u, 64u, 65u, 776u, 1080u}) {
        auto smaller = (n - 1) / kForwardWidth * kForwardWidth;
        if (smaller <= kForwardWidth) smaller = 0;
        require(prefill_storage(model, rank, n, UINT64_MAX, true).max_bytes == charge(n) &&
                prefill_storage(model, rank, n, charge(n), true).capacity == n &&
                prefill_storage(model, rank, n, charge(n) - 1, true).capacity == smaller,
                "incorrect packed capacity at a byte boundary");
    }
    require(charge(packed.capacity) <= budget && charge(packed.capacity + kForwardWidth) > budget,
            "packed span failed to fill the budget");
}

#ifdef STBL_PREFILL_BATCH_DEVICE
// Compare all bytes, including the gate/up inputs and the unused workspace tail.
void compare(Dispatcher &d, DeviceBuffer &buffer, const SwiGluView &sw) {
    ComputeError err;
    GemvTiming timing;
    auto *data = static_cast<uint8_t *>(buffer.contents());
    const auto run = [&](bool packed) {
        std::memset(data, 0xa5, bytes);
        auto *words = reinterpret_cast<uint16_t *>(data + start);
        for (size_t i = 0; i < sw.count * gu / 2; ++i) words[i] = 0x3c00 + (i * 31 + i / shape.inter) % 1024;
        CommandBatch batch;
        if (!d.begin_batch(batch, err)) throw std::runtime_error(err.format());
        const auto n = packed ? 1u : sw.count;
        for (uint32_t i = 0; i < n; ++i) {
            auto view = sw;
            if (!packed) {
                view.count = 1;
                view.gate_up_bf16 = buffer.slice(start + gu * i, gu);
                view.mid_bf16 = buffer.slice(start + sw.count * gu + mid * i, mid);
            }
            if (!d.encode_swiglu(batch, view, {&buffer, &buffer, nullptr, nullptr}, err))
                throw std::runtime_error(err.format());
        }
        if (!d.commit(batch, err) || !d.wait(batch, timing, err)) throw std::runtime_error(err.format());
        require(timing.dispatches == n, "wrong activation dispatch count");
    };
    run(false);
    const std::vector<uint8_t> expected(data, data + bytes);
    run(true);
    require(!std::memcmp(data, expected.data(), bytes), "batched activation changed output or wrote past the tail");
}
#endif

}  // namespace

int main(int argc, char **argv) try {
    check_storage();
    ComputeError err;
    BufferSlice work{1, bytes, start, scratch};
#ifdef STBL_PREFILL_BATCH_DEVICE
    require(argc == 2, "expected kernels.metal");
    std::unique_ptr<Dispatcher> device;
    DeviceBuffer buffer;
    if (!Dispatcher::create(argv[1], "", device, err) || !device->alloc_shared(bytes, buffer, err))
        throw std::runtime_error(err.format());
    work = buffer.slice(start, scratch);
#else
    (void)argc;
    (void)argv;
#endif
    BufferSlice inputs{work.buffer_id + 1, 16 + vec * kForwardWidth, 16, vec * kForwardWidth};
    BufferSlice ranks{work.buffer_id + 2, 32 + width * vec, 32, width * vec};
    std::vector<RouteSelection> routes(kForwardWidth);
    std::vector<ReadyExpertSlot> slots(shape.top_k);
    std::vector<PrefillJob> jobs(width);
    for (uint32_t i = 0; i < slots.size(); ++i) {
        auto &slot = slots[i];
        slot.expert_id = 3 * i + 1;
        slot.physical_slot = 27 - i;
        slot.gate_up.layout = slot.down.layout = WeightLayout::kBf16RowMajor;
        slot.gate_up.weights_slice = {work.buffer_id + 3 + 2 * i, gu * shape.hidden, 0, gu * shape.hidden};
        slot.down.weights_slice = {work.buffer_id + 4 + 2 * i, mid * shape.hidden, 0, mid * shape.hidden};
        for (uint32_t column = 0; column < routes.size(); ++column) {
            const auto rank = (i + 3 * column + 1) % shape.top_k;
            routes[column].top_k = shape.top_k;
            routes[column].expert_ids[rank] = slot.expert_id;
            auto &job = jobs[i * kForwardWidth + column];
            job.slot = i;
            job.pair = {column, rank};
        }
    }
    // Whole columns of ranks, long enough for the inputs or for the workspace of one job.
    const auto ranks_slice = [&](uint64_t first) {
        return BufferSlice{ranks.buffer_id, ranks.buffer_bytes, ranks.offset_bytes + first * vec, shape.top_k * vec};
    };
    const auto plan = [&](size_t n) { return plan_prefill_batch(shape, routes, slots, jobs, n, inputs, work, ranks, err); };
    // Reuse the same job table from a full submission down to a one-job tail.
    for (size_t n = width; n; --n) {
        if (!plan(n)) throw std::runtime_error(err.format());
        const auto &sw = jobs.front().swiglu;
        require(sw.count == n && sw.inter == shape.inter && sw.gate_up_bf16.offset_bytes == start &&
                sw.gate_up_bf16.length_bytes == n * gu && sw.gate_up_stride_elems == gu / 2 &&
                sw.mid_bf16.offset_bytes == start + n * gu && sw.mid_bf16.length_bytes == n * mid &&
                sw.mid_stride_elems == mid / 2, "activation includes padding or stale jobs");
        for (size_t j = 0; j < n; ++j) {
            const auto &job = jobs[j];
            const auto [column, rank] = job.pair;
            require(job.gate_up.input.offset_bytes == inputs.offset_bytes + column * vec &&
                    job.gate_up.output_bf16.offset_bytes == start + j * gu &&
                    job.down.input.offset_bytes == start + n * gu + j * mid &&
                    job.down.output_bf16.offset_bytes == ranks.offset_bytes + (column * shape.top_k + rank) * vec &&
                    job.down.route_rank == rank && job.down.expert_id == routes[column].expert_ids[rank],
                    "projection lost its input, job or original rank");
        }
#ifdef STBL_PREFILL_BATCH_DEVICE
        compare(*device, buffer, sw);
#endif
    }
    require(!plan(0) && !plan(width + 1), "invalid count accepted");
    for (auto *slice : {&inputs, &work, &ranks}) {
        const auto saved = *slice;
        slice->offset_bytes -= 2;
        require(!plan(width), "misaligned slice accepted");
        *slice = saved;
        --slice->length_bytes;
        require(!plan(width), "short slice accepted");
        *slice = saved;
    }
    const auto saved = work;
    work = {ranks.buffer_id, ranks.buffer_bytes, ranks.offset_bytes, scratch};
    require(!plan(width) && err.field == "overlap", "workspace overwrote a rank");
    work = saved;
    // One job touches the first input and rank 1 only. Every case overlaps
    // rows of other jobs, which the projection validators cannot see.
    const auto refuse_shared = [&](BufferSlice &slice, const BufferSlice &shared, const char *why) {
        const auto original = slice;
        slice = shared;
        require(!plan(1) && err.field == "overlap" && err.message.find("disjoint") != std::string::npos, why);
        slice = original;
    };
    const uint64_t last_column = (kForwardWidth - 1) * vec;
    refuse_shared(work, ranks_slice(shape.top_k), "workspace overlapped the ranks of an earlier submission");
    refuse_shared(work, {inputs.buffer_id, inputs.buffer_bytes, inputs.offset_bytes + last_column, gu + mid},
                  "workspace overlapped an input that a later submission reads");
    refuse_shared(inputs, ranks_slice(last_column / vec * shape.top_k), "inputs overlapped the ranks of another column");
    if (!plan(width)) throw std::runtime_error(err.format());
    const auto weights = slots.back().down.weights_slice;
    slots.back().down.weights_slice = work;
    require(!plan(1) && err.field == "overlap", "workspace overlapped a later expert");
    slots.back().down.weights_slice = weights;
    slots.back().expert_id = slots.front().expert_id;
    require(!plan(width) && err.field == "slots", "repeated expert in lease accepted");
    slots.back().expert_id = routes[jobs.back().pair.column].expert_ids[jobs.back().pair.rank];
    jobs.back().pair.rank ^= 1;
    require(!plan(width) && err.field == "job", "corrupted last rank accepted");
    jobs.back().pair = jobs[width - 2].pair;
    require(!plan(width) && err.field == "job", "duplicate rank destination accepted");
    jobs.front().slot = slots.size();
    require(!plan(1) && err.field == "job", "job outside the lease accepted");
    std::cout << "PASS routed prefill batch widths 1..64, rank scatter, tails, alignment, aliasing and leases\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
