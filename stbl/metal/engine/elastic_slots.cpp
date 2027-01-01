#include "metal/engine/elastic_slots.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace stbl::metal::engine {

namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// A page exists once it was written to. Done here, a slot's first read does not pay for it.
void write_pages(const stbl::metal::compute::DeviceBuffer &buffer) {
    auto *p = static_cast<volatile uint8_t *>(buffer.contents());
    for (uint64_t at = 0, bytes = buffer.bytes(); at < bytes; at += ElasticPolicy::kPageBytes) p[at] = 0;
}

ElasticOptions with_stream(ElasticOptions options, const ElasticSlots::Stream &stream) {
    const auto &cc = stream.cache().config();
    options.limits.least = cc.capacity;
    options.limits.most = cc.most;
    options.limits.step = cc.segment;
    options.limits.slot_bytes = cc.slot_cost();
    return options;
}

}  // namespace

ElasticSlots::ElasticSlots(Stream &stream, ElasticOptions options)
    : stream_(stream), options_(with_stream(std::move(options), stream)), policy_(options_.limits),
      present_(stream.cache().config().segments()) {
    stats_.opened = stats_.now = stats_.most = options_.limits.least;
    spent_.reserve(present_.size());
    if (!options_.script.empty()) {
        if (options_.script.find_first_not_of("0123456789") == std::string::npos) random_.seed(std::stoul(options_.script));
        due_ = true;
        return;
    }
    helper_ = std::thread([this] { run(); });
}

ElasticSlots::~ElasticSlots() {
    if (helper_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        helper_.join();
    }
    if (!options_.print) return;
    const ElasticStats &s = stats_;
    const auto n = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const auto why = [&](ElasticReason r) { return n(s.why[static_cast<size_t>(r)]); };
    fprintf(stderr, "[metal-elastic] slots %u at open, %u most, %u at the end | segments of %u: added %llu returned %llu refused %llu "
                    "late %llu, experts dropped %llu | returned for reserve %llu compression %llu pressure %llu swap %llu | "
                    "ms between forwards %.1f longest %.2f, helper %.1f\n",
            s.opened, s.most, s.now, options_.limits.step, n(s.added), n(s.removed), n(s.refused), n(s.late), n(s.dropped),
            why(ElasticReason::kReserve), why(ElasticReason::kCompression), why(ElasticReason::kPressure), why(ElasticReason::kSwap),
            s.settle_ms, s.longest_ms, s.helper_ms);
}

ElasticStats ElasticSlots::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

// The memory of a segment that is not there, which then counts as present. mu_ must not be held. With
// `fail` a test asks for a segment that does not exist, which the stream refuses.
std::optional<ElasticSlots::Grown> ElasticSlots::allocate(bool fail) {
    Grown grown;
    {
        std::lock_guard<std::mutex> lock(mu_);
        grown.index = static_cast<uint32_t>(std::find(present_.begin(), present_.end(), false) - present_.begin());
        if (grown.index == present_.size()) return {};
        present_[grown.index] = true;
    }
    const auto start = Clock::now();
    bool ok = false;
    try {
        std::string why;
        ok = stream_.allocate_segment(fail ? UINT32_MAX : grown.index, grown.memory, why);
        if (ok) {
            write_pages(grown.memory.slots);
            write_pages(grown.memory.exceptions);
        }
    } catch (const std::bad_alloc &) {  // as good as a refusal
    }
    std::lock_guard<std::mutex> lock(mu_);
    stats_.helper_ms += ms_since(start);
    if (ok) return grown;
    present_[grown.index] = false;
    ++stats_.refused;
    return {};
}

// Gives segments back until `target` is reached or none can go now. model_ and mu_ must be held.
void ElasticSlots::shrink(uint32_t target, std::vector<uint32_t> &dropped) {
    const size_t before = dropped.size();
    while (stats_.now > target) {
        SlotMemory memory;
        const uint32_t index = stream_.remove_segment(memory, dropped);
        if (index == cache::kNoSlot) {
            ++stats_.late;
            break;
        }
        present_[index] = false;
        spent_.push_back(std::move(memory));
        ++stats_.removed;
        stats_.now = stream_.cache().capacity();
    }
    stats_.dropped += dropped.size() - before;
    target_ = stats_.now > target ? target : kKeep;
}

void ElasticSlots::settle(std::vector<uint32_t> &dropped) {
    if (!due_.load(std::memory_order_acquire)) return;
    const auto start = Clock::now();
    if (!options_.script.empty()) return scripted(dropped);
    std::lock_guard<std::mutex> lock(mu_);
    std::string why;
    if (grown_) {
        if (stream_.add_segment(grown_->index, std::move(grown_->memory), why)) {
            ++stats_.added;
            stats_.now = stream_.cache().capacity();
            stats_.most = std::max(stats_.most, stats_.now);
        } else {
            present_[grown_->index] = false;
            ++stats_.refused;
        }
        grown_.reset();
    }
    if (target_ != kKeep) shrink(target_, dropped);
    due_ = target_ != kKeep;
    if (!spent_.empty()) cv_.notify_all();
    const double ms = ms_since(start);
    stats_.settle_ms += ms;
    stats_.longest_ms = std::max(stats_.longest_ms, ms);
}

void ElasticSlots::scripted(std::vector<uint32_t> &dropped) {
    const std::string &script = options_.script;
    const bool random = script.find_first_not_of("0123456789") == std::string::npos;
    const char op = random ? "+-.x+-.."[random_() % 8] : script[step_++ % script.size()];
    if (op == '+' || op == 'x') {
        if (auto grown = allocate(op == 'x')) {
            std::string why;
            const uint32_t index = grown->index;
            const bool ok = stream_.add_segment(index, std::move(grown->memory), why);
            std::lock_guard<std::mutex> lock(mu_);
            present_[index] = ok;
            ++(ok ? stats_.added : stats_.refused);
        }
    }
    std::lock_guard<std::mutex> lock(mu_);
    stats_.now = stream_.cache().capacity();
    stats_.most = std::max(stats_.most, stats_.now);
    if (op == '-' && stats_.now > stats_.opened) shrink(stats_.now - 1, dropped);
    spent_.clear();
}

// The smallest batch there is, unless a call is running the model and sends enough of its own.
void ElasticSlots::flush() {
    using namespace stbl::metal::compute;
    if (!flushes_) return;
    --flushes_;
    if (!std::unique_lock<std::mutex>(model_, std::try_to_lock)) return;
    ComputeError ignored;
    const Dispatcher &device = stream_.dispatcher();
    if (!scratch_.valid()) {
        if (!device.alloc_shared(128, scratch_, ignored)) return;
        std::fill_n(static_cast<uint8_t *>(scratch_.contents()), scratch_.bytes(), uint8_t{0});
    }
    SwiGluView view;
    view.inter = 16, view.count = 1, view.output_flags = kOutputBf16;
    view.gate_up_bf16 = scratch_.slice(0, 64), view.mid_bf16 = scratch_.slice(64, 32);
    device.run_swiglu(view, {&scratch_, &scratch_, nullptr, nullptr}, ignored);
}

void ElasticSlots::run() {
    std::unique_lock<std::mutex> lock(mu_);
    for (auto next = Clock::now(); !stop_;) {
        cv_.wait_until(lock, next, [this] { return stop_ || !spent_.empty(); });
        if (!spent_.empty()) {
            std::vector<SlotMemory> spent;
            spent.reserve(spent_.capacity());
            spent.swap(spent_);
            lock.unlock();
            const auto start = Clock::now();
            spent.clear();
            flushes_ = 2;  // now and with the next sample, in case the first came too early
            flush();
            lock.lock();
            stats_.helper_ms += ms_since(start);
        }
        if (stop_ || Clock::now() < next) continue;
        next = Clock::now() + options_.interval;
        lock.unlock();
        flush();
        try {
            decide();
        } catch (const std::bad_alloc &) {  // the next sample decides anew
        }
        lock.lock();
    }
}

// One look at the memory, and what follows from it. Whatever it leaves undone, settle() finds in
// target_ and grown_.
void ElasticSlots::decide() {
    ElasticSample s;
    if (!options_.sample(s.memory)) return;
    s.seconds = std::chrono::duration<double>(Clock::now().time_since_epoch()).count() * options_.time_scale;
    const auto &cache = stream_.cache();
    const auto &cc = cache.config();
    s.full = !cache.free_slots();
    s.misses = cache.stats().demand_misses;
    {
        std::lock_guard<std::mutex> lock(mu_);
        // Still on the way to fewer slots, or to one more segment: the sample says nothing about the result.
        s.slots = target_ != kKeep ? target_ : stats_.now + (grown_ ? cc.segment_slots(grown_->index) : 0);
    }
    if (options_.planned) {
        const uint64_t own = s.memory.footprint - std::min<uint64_t>(s.memory.footprint, (s.slots - cc.capacity) * cc.slot_cost());
        s.uncommitted = options_.planned - std::min(options_.planned, own);
    }
    const uint32_t target = policy_.next(s);
    if (target > s.slots) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (grown_ || target_ != kKeep) return;  // the last step still waits for a call
        }
        auto grown = allocate();
        if (!grown) return policy_.refused(s.seconds);
        std::lock_guard<std::mutex> lock(mu_);
        grown_ = std::move(grown);
        due_.store(true, std::memory_order_release);
        return;
    }
    if (target == s.slots) return;
    std::vector<uint32_t> dropped;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++stats_.why[static_cast<size_t>(policy_.reason())];
        if (grown_) {  // nobody has used it
            present_[grown_->index] = false;
            spent_.push_back(std::move(grown_->memory));
            grown_.reset();
        }
        target_ = target < stats_.now ? target : kKeep;
        due_.store(target_ != kKeep, std::memory_order_release);
    }
    // No call may come for a long time. If one runs, it does this at its next step.
    if (std::unique_lock<std::mutex> model(model_, std::try_to_lock); model) {
        std::lock_guard<std::mutex> lock(mu_);
        if (target_ != kKeep) shrink(target_, dropped);
        due_.store(target_ != kKeep, std::memory_order_release);
    }
}

}  // namespace stbl::metal::engine
