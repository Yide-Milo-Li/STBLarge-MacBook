#pragma once

// Test-only ownership of the bytes handed to the existing Qwen4 encoders.
#include <optional>
#include <stdexcept>

#include "models/qwen4_moe/metal/f11_policy.h"
#include "selection_preflight.h"

namespace stbl::metal::compute::replay {

using namespace selection;
using namespace stbl::models::qwen4_moe::metal;

inline void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}
inline void checked(bool ok, const ComputeError &err) {
    if (!ok) throw std::runtime_error(err.format());
}
inline void checked(const std::string &fault) {
    if (!fault.empty()) throw std::runtime_error(fault);
}

constexpr uint64_t kGuard = 64;
constexpr uint8_t kPoison = 0xff;
inline bool untouched(const uint8_t *p, uint64_t n) {
    return std::all_of(p, p + n, [](uint8_t x) { return x == kPoison; });
}

// Use only the eight real experts of this layer. A second, scaled input gives
// the other in-flight request different logits and outputs for the same IDs.
struct Controls {
    SelectionPool pool;
    SelectionGroup groups[2];
    MoeSublayerLayout layouts[2];
    uint32_t resident_crc = 0, exception_crc = 0;

    void load(const Dispatcher &disp, const weights::WeightStore &store, const std::string &archive) {
        SelectionManifest manifest;
        checked(choose_groups([&](SelectionGroup &g) { return checkpoint_routes(store, g); }, manifest));
        checked(check_archived_routes(manifest, archive));
        auto &g = groups[0];
        g = std::move(manifest.front());
        require(g.layer == 0 && g.input == 0, "missing main layer zero input zero");
        groups[1] = g;
        for (auto &word : groups[1].x)
            word = f32_to_bf16_rne(bf16_to_f32(word) * 0.5f);
        checked(checkpoint_routes(store, groups[1]));
        require(groups[1].routes.top_k == kRanks &&
                    std::equal(g.routes.expert_ids, g.routes.expert_ids + kRanks, groups[1].routes.expert_ids),
                "scaled input must share all eight slots");

        const auto &shape = kQwen4MoeSublayerShape;
        ComputeError err;
        LayerResidents res;
        LayerResidentOffsets offsets;
        checked(load_layer_residents(store, g.layer, shape, res, err) && layer_resident_offsets(shape, offsets, err) &&
                    disp.alloc_shared(offsets.total_bytes, pool.residents, err) &&
                    copy_layer_residents(res, shape, data(pool.residents), offsets.total_bytes, err) &&
                    describe_layer_residents(pool.residents, 0, shape, pool.router[0], pool.shared[0], err),
                err);
        require(res.layer == g.layer, "wrong resident layer");
        resident_crc = stblcrc::crc32c(0, data(pool.residents), pool.residents.bytes());

        weights::Error we;
        for (unsigned r = 0; r < kRanks; ++r) {
            auto &s = g.slots[r];
            s.physical = r;
            if (!store.locate_expert(weights::ExpertGroup::kMain, g.layer, g.routes.expert_ids[r], s.expert, we))
                throw std::runtime_error(we.format());
            const auto &p = s.expert.projections;
            require(p.size() == 2 && p[0].relative_offset == 0 && p[1].relative_offset == kGateUpPackedBytes &&
                        p[0].packed_bytes == kGateUpPackedBytes && p[1].packed_bytes == kDownPackedBytes &&
                        p[0].raw_bf16_bytes == kGateUpRawBytes && p[1].raw_bf16_bytes == kRawStride - kGateUpRawBytes &&
                        p[0].rows == kGateUpRows && p[0].k == kGateUpK && p[1].rows == kDownRows && p[1].k == kDownK,
                    "unexpected packed slot dimensions");
        }
        const uint64_t n = store.catalog().expert_store.esc_total;
        checked(disp.alloc_shared(n + f11::kSlack, pool.exceptions, err) &&
                    disp.alloc_shared(kRanks * kRawStride, pool.bf16, err) &&
                    disp.alloc_shared(kRanks * kPackedStride, pool.packed, err) &&
                    disp.alloc_shared(2 * kVectorBytes, pool.inputs, err),
                err);
        if (!store.read_into({g.slots[0].expert.combined_exception_range.file_id, 0, n}, data(pool.exceptions), n, we))
            throw std::runtime_error(we.format());
        memset(data(pool.exceptions, n), 0, f11::kSlack);
        exception_crc = stblcrc::crc32c(0, data(pool.exceptions), pool.exceptions.bytes());
        for (unsigned r = 0; r < kRanks; ++r) {
            checked(load_real_slot(store, pool, g, r));
            auto &s = pool.ready[0].bf16.emplace_back();
            s.expert_id = g.routes.expert_ids[r];
            s.physical_slot = r;
            for (unsigned p = 0; p < 2; ++p) {
                auto &a = p ? s.down : s.gate_up;
                a.layout = WeightLayout::kBf16RowMajor;
                a.weights = &pool.bf16;
                a.weights_slice =
                    pool.bf16.slice(g.slots[r].bf16_offset(p), g.slots[r].expert.projections[p].raw_bf16_bytes);
            }
        }
        pool.ready[1].bf16 = pool.ready[0].bf16;
        PreflightBuffers buf;
        checked(buf.allocate(disp, err), err);
        const ReadySlotReplayContract contract;
        for (unsigned i = 0; i < 2; ++i) {
            layouts[i] = buf.layouts[i];
            memcpy(data(pool.inputs, pool.input_slice(i).offset_bytes), groups[i].x.data(), kVectorBytes);
            PoolReport report(PoolKind::Real);
            checked(run_composition(disp, pool, groups[i], i, true, 0, true, buf, report));
        }
        require(layouts[0].total_bytes == contract.sublayer_scratch_bytes &&
                    layouts[0].routed_layout.total_bytes == contract.routed_scratch_bytes &&
                    kVectorBytes == contract.output_bytes && pool.ready[0].control.out != pool.ready[1].control.out,
                "wrong scratch contract or indistinguishable BF16 outputs");
    }

    void check_read_only() const {
        require(resident_crc == stblcrc::crc32c(0, data(pool.residents), pool.residents.bytes()) &&
                    exception_crc == stblcrc::crc32c(0, data(pool.exceptions), pool.exceptions.bytes()),
                "resident or global exception bytes changed");
    }
};

struct Key {
    uint32_t layer, expert;
    uint64_t generation;
};
using Keys = std::array<Key, kRanks>;

struct Placement {
    const char *name;
    const Dispatcher &disp;
    const Controls &source;
    const std::optional<F11Policy> policy;
    DeviceBuffer buffers[2];
    std::vector<ReadyExpertSlot> slots;
    Keys keys{};
    bool published[kRanks]{};
    unsigned pins = 0;
    bool quarantined = false;
    unsigned rank_at[kRanks]{};
    unsigned buffer_at[kRanks]{};
    uint64_t offset[kRanks]{};

    Placement(unsigned kind, const Dispatcher &dispatcher, const Controls &controls, std::optional<F11Policy> binding)
        : name(kind == 0   ? "contiguous"
               : kind == 1 ? "shuffled_holes"
                           : "split_buffers"),
          disp(dispatcher), source(controls), policy(binding), slots(kRanks) {
        constexpr unsigned order[] = {5, 2, 7, 0, 6, 4, 1, 3};
        uint64_t bytes[2] = {kGuard, kGuard};
        for (unsigned i = 0; i < kRanks; ++i) {
            rank_at[i] = kind == 0 ? i : order[i];
            const unsigned b = buffer_at[i] = kind == 2 ? i % 2 : 0;
            // Separate buffers deliberately reuse the same byte offsets.
            if (kind == 1) bytes[b] += (1 + i % 3) * 4096;
            offset[i] = bytes[b];
            bytes[b] += kPackedStride;
        }
        ComputeError err;
        for (unsigned b = 0; b < (kind == 2 ? 2u : 1u); ++b) {
            checked(disp.alloc_shared(bytes[b] + kGuard, buffers[b], err), err);
            memset(buffers[b].contents(), kPoison, buffers[b].bytes());
        }
        for (unsigned i = 0; i < kRanks; ++i)
            require(reload(i), "initial slot unavailable");
    }
    Placement(const Placement &) = delete;

    static F11KBinding binding(const ReadyProjection &p, bool down) {
        return {p.weights_slice.offset_bytes, down ? kDownRows : kGateUpRows, down ? kDownK : kGateUpK,
                p.exception_base, p.exception_length};
    }

    bool reload(unsigned i, bool truncate_down = false) {
        if (pins || quarantined) return false;
        const auto &g = source.groups[0];
        const auto &s = g.slots[rank_at[i]];
        const auto &exceptions = source.pool.exceptions;
        auto &buf = buffers[buffer_at[i]];
        const auto next = keys[i].generation + 1;
        published[i] = false;
        ReadyExpertSlot ready;
        ready.expert_id = s.expert.expert;
        ready.physical_slot = 100 + i; // Diagnostic only, deliberately unrelated to the byte address.
        memcpy(data(buf, offset[i]), data(source.pool.packed, s.packed_offset(0)), kPackedStride);
        for (unsigned p = 0; p < 2; ++p) {
            const auto &d = s.expert.projections[p];
            auto &a = p ? ready.down : ready.gate_up;
            a.weights = &buf;
            a.weights_slice = buf.slice(offset[i] + d.relative_offset, d.packed_bytes);
            a.exception_mode = ExceptionBindingMode::kGlobalList;
            a.exceptions = &exceptions;
            a.exceptions_slice = exceptions.slice(0, exceptions.bytes());
            a.exception_base = d.exception_range.offset;
            a.exception_length = d.exception_range.length;
            ComputeError err;
            auto block = binding(a, p);
            if (truncate_down && p == 1) {
                --block.exception_length;
                require(!disp.bind_f11_k_block(buf, block, err) && err.field == "f11_records",
                        "invalid second binding did not fail validation");
                return false;
            }
            checked(disp.bind_f11_k_block(buf, block, err), err);
        }
        slots[i] = ready;
        keys[i] = {s.expert.group_layer, ready.expert_id, next};
        published[i] = true;
        return true;
    }

    // The fixture always consumes this entire group. A pin protects all eight.
    bool pin(const Keys &expected) {
        if (quarantined) return false;
        for (unsigned i = 0; i < kRanks; ++i) {
            const auto &key = keys[i];
            if (!published[i] || key.layer != source.groups[0].layer || key.layer != expected[i].layer ||
                key.expert != expected[i].expert || key.expert != slots[i].expert_id ||
                key.generation != expected[i].generation)
                return false;
        }
        ++pins;
        return true;
    }

    void verify_bytes() const {
        require(pins == 0, "slot pins leaked");
        uint64_t end[2]{};
        for (unsigned i = 0; i < kRanks; ++i) {
            const auto b = buffer_at[i];
            require(untouched(data(buffers[b], end[b]), offset[i] - end[b]) &&
                        !memcmp(data(buffers[b], offset[i]), data(source.pool.packed, rank_at[i] * kPackedStride),
                                kPackedStride),
                    "slot or hole overwritten");
            end[b] = offset[i] + kPackedStride;
        }
        for (unsigned b = 0; b < 2; ++b)
            if (end[b]) require(untouched(data(buffers[b], end[b]), kGuard), "slot suffix overwritten");
    }
};

// Drop the batch before releasing the pin, including on early exit. A failed
// completion stops the replay and prevents publication of this placement.
struct PinnedBatch {
    Placement &owner;
    CommandBatch batch;
    PinnedBatch(Placement &p, const Keys &expected) : owner(p) {
        ComputeError err;
        checked(p.disp.begin_batch(batch, err), err);
        require(p.pin(expected), "cannot pin current slots");
    }
    PinnedBatch(const PinnedBatch &) = delete;
    ~PinnedBatch() {
        if (batch.in_flight()) owner.quarantined = true;
        batch = CommandBatch{};
        --owner.pins;
    }
    void commit() {
        ComputeError err;
        checked(owner.disp.commit(batch, err), err);
        require(batch.in_flight(), "commit did not retain batch");
    }
    void wait(unsigned expected) {
        GemvTiming timing;
        ComputeError err;
        if (!owner.disp.wait(batch, timing, err)) {
            owner.quarantined = true;
            throw std::runtime_error(err.format());
        }
        require(!batch.in_flight() && timing.dispatches == expected, "incomplete command batch");
    }
};

struct Frame {
    Placement &place;
    Keys expected;
    PairCode pair;
    unsigned input;
    DeviceBuffer x, scratch, out;
    MoeSublayerRequest req;
    RouteSelection routes;
    const MoeSublayerLayout &layout;

    Frame(const Frame &) = delete;
    Frame(Placement &p, PairCode code, unsigned lane, bool trace = false)
        : place(p), expected(p.keys), pair(code), input(lane), layout(p.source.layouts[trace]) {
        const auto &g = p.source.groups[lane];
        ComputeError err;
        const auto allocate = [&](DeviceBuffer &b, uint64_t bytes) {
            checked(p.disp.alloc_shared(bytes + 2 * kGuard, b, err), err);
            memset(b.contents(), kPoison, b.bytes());
            return b.slice(kGuard, bytes);
        };
        req.shape = kQwen4MoeSublayerShape;
        req.trace_flags = trace ? kFullTrace : 0;
        req.router = &p.source.pool.router[g.layer];
        req.shared = &p.source.pool.shared[g.layer];
        req.input = &x;
        req.input_slice = allocate(x, kVectorBytes);
        memcpy(data(x, kGuard), g.x.data(), kVectorBytes);
        req.scratch = &scratch;
        req.scratch_slice = allocate(scratch, layout.total_bytes);
        req.output = &out;
        req.output_slice = allocate(out, kVectorBytes);
        req.slots = p.slots.data();
        req.slot_count = p.slots.size();
        if (p.policy) {
            p.policy->bind(req);
        } else {
            req.gate_up_variant = pair_gate_up_variant(pair);
            req.down_variant = pair_down_variant(pair);
        }

        const RouterRequest router{req.shape,   req.router,        req.input,      req.input_slice,
                                   req.scratch, req.scratch_slice, req.trace_flags};
        CommandBatch batch;
        RouterPlan plan;
        GemvTiming timing;
        checked(p.disp.begin_batch(batch, err) && encode_router(p.disp, batch, router, plan, err) &&
                    p.disp.commit(batch, err) && p.disp.wait(batch, timing, err),
                err);
        require(timing.dispatches == 1 && same_slice(plan.view.weights, req.router->weights.weights_slice) &&
                    plan.layout.logits_bf16 == layout.logits_bf16,
                "wrong router plan");
        const auto *logits = reinterpret_cast<const uint16_t *>(data(scratch, kGuard + layout.logits_bf16));
        checked(select_routes(logits, req.shape.routed, routes, nullptr, err) && set_routes(req, routes, err), err);
        const auto drift = fixtures::route_difference(g.routes, routes);
        require(!drift.found, drift.text);
        canaries();
    }

    void canaries() const {
        require(!memcmp(data(x, kGuard), place.source.groups[input].x.data(), kVectorBytes), "input changed");
        for (const auto *buf : {&x, &scratch, &out})
            require(untouched(data(*buf), kGuard) && untouched(data(*buf, buf->bytes() - kGuard), kGuard),
                    "buffer guard changed");
    }

    void reset_writes() {
        // Router logits remain live. Poison all regions the second submission writes.
        for (const auto &region : fixtures::sublayer_regions(layout, req.shape)) {
            if (region.name == "logits_bf16" || region.name == "logits_f32") continue;
            memset(data(scratch, kGuard + region.offset), kPoison, region.stride * region.vectors);
        }
        memset(data(out, kGuard), kPoison, kVectorBytes);
    }

    std::string digest() const { return report::sha256_hex(data(out, kGuard), kVectorBytes); }

    void encode(PinnedBatch &cmd, bool routed_only = false) {
        MoeSublayerPlan plan;
        ComputeError err;
        require(&cmd.owner == &place, "wrong slot owner");
        const auto &disp = place.disp;
        if (routed_only) {
            // Use the same routes but give the standalone encoder exactly its
            // own scratch length and a separate guarded output.
            checked(plan_moe_sublayer(req, plan, err), err);
            auto &r = plan.routed_request;
            if (place.policy) place.policy->bind(r);
            r.scratch_slice = scratch.slice(kGuard, layout.routed_layout.total_bytes);
            r.output = &out;
            r.output_slice = req.output_slice;
            memset(data(scratch, kGuard), kPoison, layout.total_bytes);
            checked(encode_routed_experts(disp, cmd.batch, r, plan.routed, err), err);
        } else {
            checked(encode_moe_sublayer(disp, cmd.batch, req, plan, err), err);
            require(plan.dispatches == 23 && plan.layout.total_bytes == layout.total_bytes &&
                        same_slice(plan.combine.out_bf16, req.output_slice),
                    "wrong sublayer plan");
        }
        checked(fixtures::routed_plan_fault(plan, routes, place.slots, WeightLayout::kF11K, pair_gate_up_variant(pair),
                                            pair_down_variant(pair)));
        const auto &r = plan.routed;
        require(cmd.batch.dispatches() == (routed_only ? 18u : 23u) && r.dispatches == 18 && r.sum.count == kRanks &&
                    r.layout.total_bytes == layout.routed_layout.total_bytes,
                "wrong routed plan");
        for (unsigned rank = 0; rank < kRanks; ++rank) {
            const auto i = r.slot_index[rank];
            require(i < kRanks && place.rank_at[i] == rank && r.gate_up[rank].route_rank == rank &&
                        r.down[rank].route_rank == rank &&
                        f32_bits(r.sum.weights[rank]) == f32_bits(routes.weights[rank]),
                    "wrong slot, rank or weight at rank " + std::to_string(rank));
        }
    }

    void verify(bool routed_only = false) const {
        canaries();
        const auto &control = place.source.pool.ready[input].control;
        const auto *s = data(scratch, kGuard);
        const auto *y = data(out, kGuard);
        if (routed_only) {
            const uint64_t n = layout.routed_layout.total_bytes;
            require(!memcmp(s, control.scratch.data() + control.layout.routed, n) &&
                        !memcmp(y, control.scratch.data() + control.layout.routed_sum_bf16, kVectorBytes),
                    "standalone routed result differs from BF16");
            require(untouched(s + n, layout.total_bytes - n), "standalone scratch overrun");
            return;
        }
        fixtures::SublayerImage got;
        got.shape = req.shape;
        got.layout = layout;
        got.scratch.assign(s, s + layout.total_bytes);
        got.out.resize(kGateUpK);
        memcpy(got.out.data(), y, kVectorBytes);
        std::string difference;
        std::vector<std::string> only;
        if (!req.trace_flags) only = fixtures::kBf16Stages;
        if (fixtures::first_image_difference(control, got, {}, only, difference)) throw std::runtime_error(difference);
    }

    std::string serial(bool routed_only = false) {
        PinnedBatch cmd(place, expected);
        encode(cmd, routed_only);
        cmd.commit();
        cmd.wait(routed_only ? 18 : 23);
        verify(routed_only);
        return digest();
    }
};

} // namespace stbl::metal::compute::replay
