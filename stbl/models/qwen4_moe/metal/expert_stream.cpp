#include "models/qwen4_moe/metal/expert_stream.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <utility>

#include "core/crc32c.h"
#include "core/f11_format.h"
#include "metal/cache/eviction.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/expert_single.h"
#include "models/qwen4_moe/metal/forward_routes.h"

namespace stbl::models::qwen4_moe::metal {

namespace {

using namespace stbl::metal::compute;
namespace cache = stbl::metal::cache;
namespace weights = stbl::metal::weights;

bool refuse(std::string &error, const std::string &message) {
    error = message;
    return false;
}

std::string key_name(const cache::ExpertKey &key) {
    return "group " + std::to_string(key.group) + " layer " + std::to_string(key.layer) + " expert " +
           std::to_string(key.expert);
}

bool known_check(F11KBlockCheck check) {
    return check == F11KBlockCheck::kFullScan || check == F11KBlockCheck::kRecords;
}

}  // namespace

uint64_t exception_list_guard_bytes(const RoutedShape &shape) {
    const uint64_t overrun =
        std::max(f11_k_records_overrun_bytes(shape.hidden), f11_k_records_overrun_bytes(shape.inter));
    return (std::max<uint64_t>(overrun, f11::kSlack) + 15ull) & ~15ull;
}

bool StoreSlotCatalog::load(const weights::WeightStore &store, const RoutedShape &shape, std::string &error, bool include_mtp) {
    layers_ = 0;
    mtp_layers_ = 0;
    experts_ = 0;
    slot_bytes_ = 0;
    entries_.clear();
    file_paths_.clear();
    exception_file_ = weights::kInvalidFileId;
    exception_bytes_ = 0;
    side_bytes_ = 0;

    // The planner's check of the shape: both projections are K-layout blocks.
    ComputeError cerr;
    RoutedScratchLayout layout;
    if (!routed_scratch_layout(shape, kRoutedTraceNone, layout, cerr)) {
        return refuse(error, "shape: " + cerr.format());
    }
    const weights::WeightCatalog &cat = store.catalog();
    if (!cat.has_expert_store) {
        return refuse(error, "the weight store was opened without its expert store");
    }
    const weights::ExpertStoreCatalog &es = cat.expert_store;
    uint32_t layers = 0, mtp_layers = 0;
    for (const weights::ExpertGroupCatalog &g : es.groups) {
        if (g.group == weights::ExpertGroup::kMain) layers = g.layer_count;
        if (include_mtp && g.group == weights::ExpertGroup::kMtp) mtp_layers = g.layer_count;
    }
    if (layers == 0 || es.experts == 0) {
        return refuse(error, "the expert store has no main layers or no experts");
    }

    const int32_t rows[cache::kSlotBlocks] = {shape.inter * 2, shape.hidden};
    const int32_t ks[cache::kSlotBlocks] = {shape.hidden, shape.inter};
    const uint64_t block_bytes[cache::kSlotBlocks] = {f11::expert_block_bytes(rows[0], ks[0]),
                                                      f11::expert_block_bytes(rows[1], ks[1])};
    const uint64_t slot_bytes = block_bytes[0] + block_bytes[1];

    if (include_mtp && mtp_layers != 1) return refuse(error, "expected one MTP expert layer");
    std::vector<Entry> entries((static_cast<size_t>(layers) + mtp_layers) * es.experts);
    std::vector<std::string> paths;
    std::map<weights::FileId, uint32_t> file_index;
    weights::FileId exception_file = weights::kInvalidFileId;
    uint64_t exception_bytes = 0, side_bytes = 0;
    const auto align16 = [](uint64_t n) { return (n + 15ull) & ~15ull; };
    for (uint32_t layer = 0; layer < layers + mtp_layers; ++layer) {
        const auto group = layer < layers ? weights::ExpertGroup::kMain : weights::ExpertGroup::kMtp;
        const uint32_t local = layer < layers ? layer : layer - layers;
        for (uint32_t expert = 0; expert < es.experts; ++expert) {
            const std::string name = std::string(weights::expert_group_name(group)) + " layer " + std::to_string(local) + " expert " + std::to_string(expert);
            weights::ExpertDescriptor d;
            weights::Error werr;
            if (!store.locate_expert(group, local, expert, d, werr)) {
                return refuse(error, name + ": " + werr.format());
            }
            if (!validate_expert_slot_partition(d, slot_bytes, cerr)) {
                return refuse(error, name + ": " + cerr.format());
            }
            if (d.projections.size() != cache::kSlotBlocks || d.slot_range.length != slot_bytes ||
                d.slot_range.file_id != d.layer_file_id) {
                return refuse(error, name + ": the slot is not " + std::to_string(slot_bytes) +
                                         " bytes of two blocks in its layer file");
            }
            Entry &entry = entries[static_cast<size_t>(layer) * es.experts + expert];
            uint64_t at = 0;
            for (uint32_t b = 0; b < cache::kSlotBlocks; ++b) {
                const weights::ExpertProjectionDescriptor &p = d.projections[b];
                if (p.rows != rows[b] || p.k != ks[b] || p.packed_bytes != block_bytes[b] || p.relative_offset != at) {
                    return refuse(error, name + ": block " + std::to_string(b) + " is " + std::to_string(p.rows) + "x" +
                                             std::to_string(p.k) + " at " + std::to_string(p.relative_offset) +
                                             ", not " + std::to_string(rows[b]) + "x" + std::to_string(ks[b]) + " at " +
                                             std::to_string(at));
                }
                if (exception_file == weights::kInvalidFileId) exception_file = p.exception_range.file_id;
                // In this order no sum is formed that could wrap.
                if (p.exception_range.file_id != exception_file || p.exception_range.offset > es.esc_total ||
                    p.exception_range.length > es.esc_total - p.exception_range.offset) {
                    return refuse(error, name + ": block " + std::to_string(b) + " has exceptions [" +
                                             std::to_string(p.exception_range.offset) + ", +" +
                                             std::to_string(p.exception_range.length) + ") outside a list of " +
                                             std::to_string(es.esc_total) + " bytes");
                }
                // Row records use absolute cursors, including empty ranges. Only a suffix
                // unused by every enabled block can be left out of the shared buffer.
                exception_bytes = std::max(exception_bytes, p.exception_range.offset + p.exception_range.length);
                entry.source.blocks[b] = cache::BlockSpec{at, block_bytes[b], p.crc_block};
                entry.blocks[b] = Block{rows[b], ks[b], p.exception_range.offset, p.exception_range.length};
                at += block_bytes[b];
            }
            const auto found = file_index.find(d.layer_file_id);
            if (found == file_index.end()) {
                entry.source.file = static_cast<uint32_t>(paths.size());
                file_index.emplace(d.layer_file_id, entry.source.file);
                paths.push_back(store.file_path(d.layer_file_id));
            } else {
                entry.source.file = found->second;
            }
            entry.source.offset = d.slot_range.offset;
            // The index chains the blocks' exceptions, so one read covers an expert's.
            const Block *const b = entry.blocks;
            if (b[1].exception_base != b[0].exception_base + b[0].exception_length)
                return refuse(error, name + ": the exceptions of its blocks are apart");
            cache::SideSource &side = entry.source.side;
            side.offset = b[0].exception_base;
            side.bytes[0] = b[0].exception_length, side.bytes[1] = b[1].exception_length;
            side.at[1] = align16(side.bytes[0] + f11_k_records_overrun_bytes(ks[0]));
            side_bytes = std::max(side_bytes, align16(side.at[1] + side.bytes[1] + f11_k_records_overrun_bytes(ks[1])));
        }
    }

    for (Entry &entry : entries) entry.source.side.file = static_cast<uint32_t>(paths.size());
    paths.push_back(store.file_path(exception_file));

    layers_ = layers;
    mtp_layers_ = mtp_layers;
    experts_ = es.experts;
    slot_bytes_ = slot_bytes;
    entries_.swap(entries);
    file_paths_.swap(paths);
    exception_file_ = exception_file;
    exception_bytes_ = exception_bytes;
    side_bytes_ = side_bytes;
    return true;
}

bool StoreSlotCatalog::checksum_exceptions(const weights::WeightStore &store, std::string &error) {
    // The entries' ranges follow one another in catalog order.
    std::vector<uint8_t> chunk(static_cast<size_t>(std::min<uint64_t>(exception_bytes_, 8ull << 20)));
    uint64_t have = 0, end = 0;  // the chunk is the file's [end - have, end)
    for (Entry &entry : entries_) {
        cache::SideSource &side = entry.source.side;
        uint64_t at = side.offset;
        const uint64_t stop = at + side.bytes[0] + side.bytes[1];
        uint32_t crc = 0;
        while (at < stop) {
            if (at >= end || at < end - have) {
                weights::Error werr;
                have = std::min<uint64_t>(chunk.size(), exception_bytes_ - at);
                if (!store.read_into(weights::ByteRange{exception_file_, at, have}, chunk.data(), static_cast<size_t>(have), werr))
                    return refuse(error, "exception list: " + werr.format());
                end = at + have;
            }
            const uint64_t n = std::min(stop, end) - at;
            crc = stblcrc::crc32c(crc, chunk.data() + (at - (end - have)), static_cast<size_t>(n));
            at += n;
        }
        side.crc32c = crc;
    }
    return true;
}

const StoreSlotCatalog::Entry *StoreSlotCatalog::entry(const cache::ExpertKey &key) const {
    if (key.group > 1 || key.layer >= (key.group ? mtp_layers_ : layers_) || key.expert >= experts_) return nullptr;
    return &entries_[key.ordinal(layers_) * experts_ + key.expert];
}

bool StoreSlotCatalog::locate(const cache::ExpertKey &key, cache::SlotSource &out, std::string &error) const {
    const Entry *e = entry(key);
    if (!e) return refuse(error, "the store has no slot for " + key_name(key));
    out = e->source;
    return true;
}

MetalSlotBinder::MetalSlotBinder(const Dispatcher &dispatcher,
                                 DeviceBuffer &slots,
                                 const StoreSlotCatalog &catalog,
                                 F11KBlockCheck check)
    : dispatcher_(dispatcher), slots_(slots), catalog_(catalog), check_(check) {}

bool MetalSlotBinder::bind(const cache::BlockBinding &block, std::string &error) {
    const StoreSlotCatalog::Entry *e = catalog_.entry(block.key);
    if (!e) return refuse(error, "the store has no slot for " + key_name(block.key));
    if (block.block >= cache::kSlotBlocks) {
        return refuse(error, "a slot has no block " + std::to_string(block.block));
    }
    const cache::BlockSpec &spec = e->source.blocks[block.block];
    // The block where the catalog puts it inside the slot the cache names: a binding at any other
    // offset would describe other bytes than the ones that were read and checked.
    DeviceBuffer *slots = &slots_;
    uint32_t at = block.slot;
    if (segments_ && block.slot >= config_.capacity) {
        if (block.slot >= config_.most) return refuse(error, "the cache has no slot " + std::to_string(block.slot));
        slots = &(*segments_)[config_.segment_of(block.slot)].slots;
        at = config_.place_of(block.slot);
    }
    uint64_t slot_at = 0, want_at = 0;
    if (!checked_mul_u64(at, catalog_.slot_bytes(), slot_at) || !checked_add_u64(slot_at, spec.offset, want_at) ||
        block.buffer_offset != want_at || block.bytes != spec.bytes) {
        return refuse(error, "block " + std::to_string(block.block) + " of " + key_name(block.key) + " is " +
                                 std::to_string(block.bytes) + " bytes at " + std::to_string(block.buffer_offset) +
                                 ", not " + std::to_string(spec.bytes) + " bytes at offset " +
                                 std::to_string(spec.offset) + " of slot " + std::to_string(block.slot));
    }
    const StoreSlotCatalog::Block &b = e->blocks[block.block];
    const F11KBinding binding{block.buffer_offset, b.rows, b.k, b.exception_base, b.exception_length};
    ComputeError cerr;
    if (!dispatcher_.bind_f11_k_block(*slots, binding, check_, cerr)) {
        return refuse(error, cerr.format());
    }
    return true;
}

ExpertStream::~ExpertStream() = default;

bool ExpertStream::open(const Dispatcher &dispatcher,
                        const weights::WeightStore &store,
                        const ExpertStreamConfig &config,
                        std::unique_ptr<ExpertStream> &out,
                        std::string &error,
                        cache::CacheBudget *budget,
                        const PlanBuffers &plan) {
    out.reset();
    error.clear();
    if (!known_check(config.block_check)) {
        return refuse(error, "unknown block check " + std::to_string(static_cast<int>(config.block_check)));
    }
    if (config.capacity == 0) return refuse(error, "a stream needs at least one slot");
    if (!config.forward_width || config.forward_width > kForwardWidth)
        return refuse(error, "forward width must be 1..8");

    std::unique_ptr<ExpertStream> s(new ExpertStream());
    s->dispatcher_ = &dispatcher;
    s->config_ = config;
    if (!s->catalog_.load(store, config.shape, error, config.include_mtp)) return false;
    if (s->catalog_.experts() != config.shape.num_experts) {
        return refuse(error, "the store holds " + std::to_string(s->catalog_.experts()) + " experts per layer, the shape " +
                                 std::to_string(config.shape.num_experts));
    }

    if (config.sample_store) {
        if (!store.verify(weights::VerifyMode::kSample, config.sample_seed, s->sample_report_)) {
            std::string why = "no failure recorded";
            if (!s->sample_report_.failures.empty()) {
                const weights::FailureDetail &f = s->sample_report_.failures.front();
                why = f.kind + ": " + f.message;
            }
            return refuse(error, "the store failed its sample verification: " + why);
        }
    }

    cache::CacheConfig cc;
    cc.capacity = config.capacity;
    cc.slot_bytes = s->catalog_.slot_bytes();
    cc.layers = s->catalog_.layers();
    cc.mtp_layers = s->catalog_.mtp_layers();
    cc.mtp_pins = config.include_mtp ? config.shape.top_k : 0;
    cc.experts = s->catalog_.experts();
    cc.top_k = static_cast<uint32_t>(std::min<uint64_t>(cc.experts, uint64_t{config.shape.top_k} * config.forward_width));
    cc.pinned_routes = config.pinned_routes;
    cc.prefetch_round = config.prefetch_round;
    cc.prefetch_after_prompt = config.prefetch_after_prompt;
    cc.readers = config.readers;

    const uint64_t guard = exception_list_guard_bytes(config.shape);
    uint64_t slot_total = 0, exception_total = 0;
    if (!checked_add_u64(s->catalog_.exception_bytes(), guard, exception_total))
        return refuse(error, "the exception list overflows uint64");
    cache::CacheConfig apart = cc;
    apart.side_bytes = s->catalog_.side_bytes();
    // The plan below may still lower the capacity, which favours the slots further.
    const uint64_t most = budget ? budget->slots_that_fit(apart, dispatcher.device_caps().max_buffer_length_bytes) : cc.capacity;
    uint64_t sides = 0;
    const bool fits = checked_mul_u64(most, apart.side_bytes, sides);
    s->slot_exceptions_ = config.exceptions == ExceptionPlace::kSlots ||
                          (config.exceptions == ExceptionPlace::kAuto && fits && sides < exception_total);
    if (s->slot_exceptions_) {
        cc = apart;
        exception_total = 0;
        if (!s->catalog_.checksum_exceptions(store, error)) return false;
    }
    if (plan) plan(cc, exception_total);
    if (budget) {
        if (!checked_add_u64(budget->pending, exception_total, budget->pending))
            return refuse(error, "the pending memory budget overflows uint64");
        if (!budget->limit(cc, dispatcher.device_caps().max_buffer_length_bytes, error)) return false;
        s->config_.capacity = cc.capacity;
    }
    if (config.most) {
        uint64_t most = std::min<uint64_t>(config.most, (uint64_t{cc.layers} + cc.mtp_layers) * cc.experts);
        if (config.most_bytes) most = std::min(most, config.most_bytes / cc.slot_cost());
        if (most > cc.capacity) {
            if (!config.segment) return refuse(error, "a stream that grows needs a segment size");
            cc.most = static_cast<uint32_t>(most);
            cc.segment = config.segment;
        }
    }
    if (!checked_mul_u64(cc.capacity, cc.slot_bytes, slot_total) ||
        (s->slot_exceptions_ && !checked_mul_u64(cc.capacity, cc.side_bytes, exception_total)))
        return refuse(error, "the cache buffer overflows uint64");
    ComputeError cerr;
    if (!dispatcher.alloc_shared(slot_total, s->slots_, cerr)) {
        return refuse(error, "cache buffer of " + std::to_string(slot_total) + " bytes: " + cerr.format());
    }
    if (!dispatcher.alloc_shared(exception_total, s->exceptions_, cerr)) {
        return refuse(error, "exceptions of " + std::to_string(exception_total) + " bytes: " + cerr.format());
    }
    uint8_t *exceptions = static_cast<uint8_t *>(s->exceptions_.contents());
    if (!s->slot_exceptions_) {
        const uint64_t list_bytes = s->catalog_.exception_bytes();
        weights::Error werr;
        if (list_bytes && !store.read_into(weights::ByteRange{s->catalog_.exception_file(), 0, list_bytes}, exceptions,
                                           static_cast<size_t>(list_bytes), werr)) {
            return refuse(error, "exception list: " + werr.format());
        }
        memset(exceptions + list_bytes, 0, static_cast<size_t>(guard));
    }

    if (!s->files_.open(s->catalog_.file_paths(), config.uncached_reads, error)) return false;
    s->binder_.reset(new MetalSlotBinder(dispatcher, s->slots_, s->catalog_, config.block_check));
    if (cc.segments()) {
        s->segments_.resize(cc.segments());
        s->binder_->use_segments(&s->segments_, cc);
    }

    // Never off here: a bind by records relies on the bytes being the store's.
    cc.verify_crc = true;
    // Unless a caller chooses, limit concurrent parts of a load to the measured M5 Pro configuration.
    const auto &caps = dispatcher.device_caps();
    const bool measured = config.uncached_reads && cc.readers == 8 && cc.slot_bytes == kQwen4SlotBytes &&
                          caps.has_unified_memory && caps.name == "Apple M5 Pro";
    cc.parallel_crc = config.slot_crc == SlotCrc::kParallel || (config.slot_crc == SlotCrc::kMeasured && measured);
    s->parallel_crc_ = cc.parallel_crc;
    cache::ByteSource *source = &s->files_;
    if (config.fault_source) {
        config.fault_source->attach(s->files_);
        source = config.fault_source;
    }
    if (!cache::ExpertCache::create(cc, static_cast<uint8_t *>(s->slots_.contents()), s->slots_.bytes(), s->catalog_,
                                    *source, *s->binder_, cache::make_lru_policy(), s->cache_, error,
                                    s->slot_exceptions_ ? exceptions : nullptr, s->slot_exceptions_ ? exception_total : 0)) {
        return false;
    }
    out = std::move(s);
    return true;
}

ExpertStream::Place ExpertStream::place(uint32_t slot) const {
    const cache::CacheConfig &cc = cache_->config();
    if (slot < cc.capacity) return {&slots_, &exceptions_, slot};
    const SlotMemory &m = segments_[cc.segment_of(slot)];
    return {&m.slots, slot_exceptions_ ? &m.exceptions : &exceptions_, cc.place_of(slot)};
}

uint64_t ExpertStream::segment_bytes() const {
    const cache::CacheConfig &cc = cache_->config();
    return (cache_->capacity() - cc.capacity) * cc.slot_cost();
}

bool ExpertStream::allocate_segment(uint32_t index, SlotMemory &out, std::string &error) const {
    const cache::CacheConfig &cc = cache_->config();
    if (index >= cc.segments()) return refuse(error, "the cache has no segment " + std::to_string(index));
    SlotMemory memory;
    ComputeError cerr;
    const uint64_t count = cc.segment_slots(index);
    if (!dispatcher_->alloc_shared(count * cc.slot_bytes, memory.slots, cerr) ||
        (slot_exceptions_ && !dispatcher_->alloc_shared(count * cc.side_bytes, memory.exceptions, cerr)))
        return refuse(error, "a segment of " + std::to_string(count) + " slots: " + cerr.format());
    out = std::move(memory);
    return true;
}

bool ExpertStream::add_segment(uint32_t index, SlotMemory &&memory, std::string &error) {
    const cache::CacheConfig &cc = cache_->config();
    if (index >= segments_.size() || segments_[index].slots.valid()) return refuse(error, "segment " + std::to_string(index) + " cannot be added");
    const uint64_t count = cc.segment_slots(index);
    if (memory.slots.bytes() != count * cc.slot_bytes || memory.exceptions.bytes() != (slot_exceptions_ ? count * cc.side_bytes : 0))
        return refuse(error, "segment " + std::to_string(index) + " does not hold " + std::to_string(count) + " slots");
    SlotMemory &m = segments_[index];
    m = std::move(memory);
    if (cache_->add_segment(index, static_cast<uint8_t *>(m.slots.contents()), static_cast<uint8_t *>(m.exceptions.contents()), error)) return true;
    m = {};
    return false;
}

uint32_t ExpertStream::remove_segment(SlotMemory &memory, std::vector<uint32_t> &dropped) {
    const uint32_t index = cache_->remove_segment(dropped);
    if (index == cache::kNoSlot) return index;
    memory = std::move(segments_[index]);
#ifdef STBL_DECODE_FIXTURE
    // A test then notices a batch that still reads the slots, or one that is encoded against them.
    memset(memory.slots.contents(), 0xEE, memory.slots.bytes());
#endif
    return index;
}

bool ExpertStream::ready_slot(const cache::LeasedSlot &leased, ReadyExpertSlot &out, std::string &error) const {
    const StoreSlotCatalog::Entry *e = catalog_.entry(leased.key);
    if (!e) return refuse(error, "the store has no slot for " + key_name(leased.key));
    const uint64_t key_index = leased.key.ordinal(catalog_.layers()) * catalog_.experts() + leased.key.expert;
    uint64_t slot_at = 0;
    const cache::CacheConfig &cc = cache_->config();
    if (leased.slot >= std::max(cc.capacity, cc.most) || !checked_mul_u64(cc.place_of(leased.slot), catalog_.slot_bytes(), slot_at) ||
        leased.buffer_offset != slot_at) {
        return refuse(error, key_name(leased.key) + ": slot " + std::to_string(leased.slot) + " at offset " +
                                 std::to_string(leased.buffer_offset) + " is not a slot of this cache");
    }
    const cache::SlotInfo info = cache_->slot(leased.slot);
    if (info.state != cache::SlotState::kReady || info.key != key_index || info.generation != leased.generation ||
        info.pins == 0) {
        return refuse(error, key_name(leased.key) + ": slot " + std::to_string(leased.slot) + " generation " +
                                 std::to_string(leased.generation) + " is not a pinned ready slot of that key (now " +
                                 cache::slot_state_name(info.state) + ", generation " + std::to_string(info.generation) +
                                 ", " + std::to_string(info.pins) + " pins)");
    }
    // The pin keeps the slot's segment where it is.
    const Place place = this->place(leased.slot);
    out = ReadyExpertSlot{};
    out.expert_id = leased.key.expert;
    out.physical_slot = leased.slot;
    ReadyProjection *projections[cache::kSlotBlocks] = {&out.gate_up, &out.down};
    for (uint32_t b = 0; b < cache::kSlotBlocks; ++b) {
        ReadyProjection &p = *projections[b];
        p.layout = WeightLayout::kF11K;
        p.weights = place.slots;
        p.weights_slice = place.slots->slice(slot_at + e->source.blocks[b].offset, e->source.blocks[b].bytes);
        p.exceptions = place.exceptions;
        if (slot_exceptions_) {
            // The window runs to the next block's exceptions, or the end of the area.
            const uint64_t area = catalog_.side_bytes(), at = e->source.side.at[b];
            const uint64_t end = b + 1 < cache::kSlotBlocks ? e->source.side.at[b + 1] : area;
            p.exception_mode = ExceptionBindingMode::kBoundedWindow;
            p.exceptions_slice = place.exceptions->slice(place.at * area + at, end - at);
        } else {
            p.exception_mode = ExceptionBindingMode::kGlobalList;
            p.exceptions_slice = exceptions_.slice(0, exceptions_.bytes());
        }
        p.exception_base = e->blocks[b].exception_base;
        p.exception_length = e->blocks[b].exception_length;
    }
    return true;
}

bool ExpertStream::ready_slots(const cache::RouteLease &lease,
                               std::vector<ReadyExpertSlot> &out,
                               std::string &error,
                               bool at_acquire) const {
    out.clear();
    out.reserve(lease.slots().size());
    for (const cache::LeasedSlot &leased : lease.slots()) {
        if (at_acquire && !leased.ready) continue;
        ReadyExpertSlot slot;
        if (!ready_slot(leased, slot, error)) {
            out.clear();
            return false;
        }
        out.push_back(slot);
    }
    return true;
}

bool ExpertStream::load_all(int64_t timeout_ms, LoadAllReport &report, std::string &error) {
    report = LoadAllReport{};
    const uint32_t layers = catalog_.layers() + catalog_.mtp_layers(), experts = catalog_.experts(), top_k = config_.shape.top_k;
    const uint64_t all = static_cast<uint64_t>(layers) * experts;
    if (const uint32_t slots = cache_->capacity(); slots < all) {
        return refuse(error, "a cache of " + std::to_string(slots) + " slots does not hold the store's " +
                                 std::to_string(all) + " experts");
    }
    const auto start = std::chrono::steady_clock::now();
    const cache::CacheStats before = cache_->stats();
    std::vector<cache::ExpertKey> keys(top_k);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        // A lease takes at most top_k keys, and its loads run on the readers side by side.
        for (uint32_t first = 0; first < experts; first += top_k) {
            const uint32_t count = std::min(top_k, experts - first);
            for (uint32_t i = 0; i < count; ++i) keys[i] = cache::ExpertKey::from_ordinal(catalog_.layers(), layer, first + i);
            cache::RouteLease lease;
            if (!cache_->acquire(keys.data(), count, lease, error)) return false;
            const cache::WaitResult landed = cache_->wait(lease, timeout_ms, error);
            cache_->release(lease);
            if (landed != cache::WaitResult::kReady) return false;
        }
    }
    const cache::CacheStats after = cache_->stats();
    report.slots = after.loads - before.loads;
    report.read_bytes = after.read_bytes - before.read_bytes;
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
