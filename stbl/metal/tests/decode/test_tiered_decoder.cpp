// Failures of the tiered K/V window inside a whole decoder, on a converted decode --write-fixture
// checkpoint: refused settings, a spill file that loses its data, missing memory, a trace that can
// no longer be written and a submission whose completion is unknown. After every failure that
// allows it, the recovered sequence must match an undisturbed one byte for byte.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

#include "fail_allocation.h"
#include "models/qwen4_moe/metal/layer_prefill.h"
#include "models/qwen4_moe/metal/mtp_decoder.h"
#include "stbl.h"

extern "C" int stbl_metal_kv_stats(stbl_model *, uint64_t *, size_t);

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;
namespace fs = std::filesystem;

namespace stbl::models::qwen4_moe::metal {
struct DecoderFaultTest {
    static void trace(Qwen4Decoder &d, std::shared_ptr<KvTrace> trace) { d.config_.kv_trace = std::move(trace); }

    static uint64_t resident_bytes(const DecodeWeights &weights) {
        uint64_t bytes = 0;
        for (const auto &entry : weights.resident) bytes += entry.second.bytes();
        return bytes;
    }

    static uint64_t allocated(const Qwen4Decoder &d) {
        return resident_bytes(d.weights_) + d.residents_.bytes() + d.work_.bytes() + d.state_.bytes() + d.logits_.bytes();
    }

    static uint64_t allocated(const MtpDecoder &head) {
        if (head.layer_.kv_attention_ != head.parent_.kv_attention_)
            throw std::runtime_error("MTP did not share the main decoder's KV workspace");
        return allocated(head.layer_) + head.carry_.size() * sizeof(uint16_t);
    }

    // Isolate the first gather from the allocations in the rest of a forward.
    static bool fail_first_gather(Qwen4Decoder &d, int64_t allocation) {
        const auto &layers = d.shape().qsa;
        const uint32_t layer = std::find(layers.begin(), layers.end(), true) - layers.begin();
        if (layer == layers.size() || !d.gather_kv(layer) || d.columns_) return false;
        ComputeError err;
        CommandBatch batch;
        const auto view = d.qsa_view(layer);
        if (!qsa_write_blocks(d.shape(), view, d.qsa_entries_[layer][0], err) || !d.disp_.begin_batch(batch, err))
            throw std::runtime_error(err.format());
        allocations_left = allocation;
        const bool ok = d.encode_selected(layer, view, batch, err);
        const bool hit = allocations_left < 0;
        allocations_left = -1;
        return hit && !ok && err.field == "tiered KV";
    }
};
}  // namespace stbl::models::qwen4_moe::metal

namespace {

using Bytes = std::vector<uint8_t>;
constexpr uint32_t kHot = 4;
constexpr uint32_t kContext = 64;
// With a budget of two groups, position 13 selects among three complete ones. Two of them are
// cold, so every query from here on has to read the spill file.
constexpr size_t kPrefix = 13;
const std::vector<int> kPrompt{1, 7, 3, 11, 12, 1, 20, 14, 9, 25, 4, 30, 6, 17, 2, 19, 8, 22, 5, 10, 13};

void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F>
std::string refused(F call, const std::string &reason) {
    try {
        call();
    } catch (const std::exception &e) {
        const std::string what = e.what();
        require(what.find(reason) != std::string::npos, "expected \"" + reason + "\", got \"" + what + "\"");
        return what;
    }
    throw std::runtime_error("missing refusal for " + reason);
}

Bytes save(Qwen4Decoder &d) {
    Bytes blob(d.state_size());
    require(d.save_state(blob.data(), blob.size()) == blob.size(), "short save");
    return blob;
}

void load(Qwen4Decoder &d, const Bytes &image) { d.load_state(image.data(), image.size()); }

int32_t feed(Qwen4Decoder &d, size_t first, size_t count) {
    int32_t chosen[kForwardWidth] = {-1};
    uint32_t width = 0;
    for (size_t end = first + count; first < end; first += width) {
        width = static_cast<uint32_t>(std::min<size_t>(kForwardWidth, end - first));
        int64_t input[kForwardWidth];
        std::copy_n(kPrompt.data() + first, width, input);
        DecodeTokenReport report;
        std::string why;
        const bool ok = width == 1 ? d.step(input[0], chosen[0], report, why) : d.forward(input, width, chosen, report, why);
        if (!ok) throw std::runtime_error(why);
    }
    return chosen[width - 1];
}

// The store unlinks its files at once, so only their descriptors can still be found.
template <class F>
void each_spill(F visit) {
    unsigned found = 0;
    for (int fd = 3; fd < 1024; ++fd) {
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink || !st.st_size) continue;
        visit(fd, st.st_size);
        ++found;
    }
    require(found, "no spill file is open");
}

struct Fixture {
    std::string root, ckpt, dir;
    std::unique_ptr<Dispatcher> device;
    std::unique_ptr<weights::WeightStore> store;
    std::unique_ptr<ExpertStream> stream;
    ModelShape shape;

    Fixture(std::string stbl, std::string checkpoint, std::string scratch)
        : root(std::move(stbl)), ckpt(std::move(checkpoint)), dir(std::move(scratch)) {
        const auto dense = root + "/metal/compute/kernels_dense.metal", qwen = root + "/models/qwen4_moe/metal/kernels_qwen4.metal";
        ComputeError err;
        if (!Dispatcher::create(root + "/metal/compute/kernels.metal", "", device, err) ||
            !load_decode_libraries(*device, dense, qwen, err) || !load_forward_libraries(*device, dense, qwen, true, err))
            throw std::runtime_error(err.format());
        weights::Error we;
        if (!weights::WeightStore::open(ckpt, {ckpt + ".f11", ckpt + ".f11res"}, weights::qwen4_moe_registry_spec(), store, we))
            throw std::runtime_error(we.format());
        CkptMeta meta;
        std::string why;
        require(meta.open(ckpt, why), why);
        if (!config_shape(meta, shape, err)) throw std::runtime_error(err.format());
        shape.ngram_rows = 64;  // decode --write-fixture
        ExpertStreamConfig config;
        config.shape = {static_cast<int32_t>(shape.hidden), static_cast<int32_t>(shape.inter), shape.experts, shape.top_k};
        config.forward_width = kForwardWidth;
        config.capacity = (2 * kForwardWidth + 1) * shape.top_k;
        config.include_mtp = true;
        config.sample_store = false;
        require(ExpertStream::open(*device, *store, config, stream, why), why);
    }

    void load_tiered() {
        ComputeError err;
        if (!device->load_library(kTieredLibrary, root + "/models/qwen4_moe/metal/kernels_qwen4_tiered.metal", err))
            throw std::runtime_error(err.format());
    }

    bool open(const Qwen4DecoderConfig &config, std::unique_ptr<Qwen4Decoder> &out, std::string &why,
              uint64_t *staged_bytes = nullptr) {
        DecodeWeights staged;
        ComputeError err;
        if (!stage_decode_fixture(*device, *store, shape, staged, err)) throw std::runtime_error(err.format());
        if (staged_bytes) *staged_bytes = DecoderFaultTest::resident_bytes(staged);
        return Qwen4Decoder::open(*device, *store, *stream, std::move(staged), config, out, why);
    }

    Qwen4DecoderConfig options(uint32_t hot = kHot) const {
        Qwen4DecoderConfig config;
        config.context = kContext;
        config.kv = {hot, dir};
        return config;
    }

    std::unique_ptr<Qwen4Decoder> decoder(const Qwen4DecoderConfig &config, MtpDecoder *&head) {
        std::unique_ptr<Qwen4Decoder> d;
        std::string why;
        require(open(config, d, why), why);
        reference::MtpConfig mtp;
        mtp.now = [] { return 1.0; };  // equal costs make the saved draft rule comparable
        auto layer = std::make_unique<MtpDecoder>(*d, *store, mtp);
        head = layer.get();
        d->attach_mtp(std::move(layer), mtp.norm_per_stream);
        return d;
    }
};

// What an undisturbed sequence gives from the end of the prefix.
struct Expected {
    Bytes prefix, block, rolled, after;
    std::vector<reference::DraftPrediction> drafts;
    int32_t next = -1;
};

void check_drafts(const std::vector<reference::DraftPrediction> &actual, const Expected &expected) {
    const auto same = [](const auto &a, const auto &b) {
        return a.token == b.token && a.alternate == b.alternate && a.margin == b.margin;
    };
    require(std::equal(actual.begin(), actual.end(), expected.drafts.begin(), expected.drafts.end(), same), "drafts differ");
}

Expected run(Qwen4Decoder &d, MtpDecoder &head) {
    Expected e;
    feed(d, 0, kPrefix);
    // A pending forward has a size too, and folding it for the save must not change that size.
    const auto size = d.state_size();
    e.prefix = save(d);
    require(e.prefix.size() == size && d.state_size() == size && save(d) == e.prefix, "the fold changed the state size or a second save");
    e.drafts = head.draft(d.history(), kPrompt[kPrefix], nullptr);
    require(e.drafts.size() > 1, "the fixture needs an extended draft");
    require(save(d) == e.prefix, "speculative rows entered the state");

    feed(d, kPrefix, kForwardWidth);
    const auto whole = d.state_size();
    std::string why;
    require(d.rollback(3, why), why);
    const auto kept = d.state_size();
    require(kept < whole, "a rollback kept the size of the dropped rows");
    e.rolled = save(d);
    require(e.rolled.size() == kept && d.state_size() == kept, "the state size changed with the fold after a rollback");

    load(d, e.prefix);
    feed(d, kPrefix, kForwardWidth);
    e.block = save(d);
    load(d, e.prefix);
    e.next = feed(d, kPrefix, 1);
    e.after = save(d);
    return e;
}

// Run on from the prefix, first with a draft so that both sequences have to be whole.
void check_continues(Qwen4Decoder &d, MtpDecoder &head, const Expected &e, const std::string &where) {
    require(d.position() == kPrefix && save(d) == e.prefix, where + ": the recovered prefix differs");
    check_drafts(head.draft(d.history(), kPrompt[kPrefix], nullptr), e);
    require(feed(d, kPrefix, 1) == e.next && save(d) == e.after, where + ": the continuation differs");
}

void check_open(Fixture &f) {
    std::unique_ptr<Qwen4Decoder> d;
    std::string why;
    const auto rejects = [&](Qwen4DecoderConfig config, const char *reason) {
        why.clear();
        require(!f.open(config, d, why) && !d && why.find(reason) != std::string::npos,
                std::string("open did not refuse ") + reason + ": " + why);
    };
    // The first eviction can be thousands of tokens away. Nothing may wait until then to complain.
    rejects(f.options(), "qwen4_tiered");
    f.load_tiered();
    rejects(f.options(6), "multiple of four");
    auto config = f.options();
    config.kv.directory.clear();
    rejects(config, "scratch directory");
}

// Compare the net allocations after staging. The last commit can spill a group that no query reads.
void check_budget(Fixture &f) {
    std::string why;
    const auto check = [&](uint32_t context, uint32_t hot) {
        auto config = f.options(hot);
        config.context = context;
        std::unique_ptr<Qwen4Decoder> d;
        uint64_t staged = 0;
        require(f.open(config, d, why, &staged), why);
        const uint64_t cold = hot && context > hot ? (context - hot - 1) / 4 : 0;
        const uint64_t groups = std::min<uint64_t>(cold, kForwardWidth * (f.shape.index_budget / 4));
        const uint64_t maps = (cold + groups) * sizeof(uint32_t);
        const uint64_t staging = d->kv_stats()[5];
        require(bool(staging) == bool(cold), "wrong tiered staging boundary");
        require(d->prepare_kv_staging(why) && d->kv_stats()[5] == staging, "preflight changed an eager or empty workspace");
        for (uint32_t drafts : {0u, 1u, 7u}) {
            uint64_t budget = 0;
            require(decoder_budget_bytes(*f.device, f.shape, config, kForwardWidth, drafts, budget, why), why);
            auto lazy = config;
            lazy.lazy_staging = true;
            uint64_t planned = 0;
            require(decoder_budget_bytes(*f.device, f.shape, lazy, kForwardWidth, drafts, planned, why), why);
            require(planned == budget, "deferred staging changed the expert budget");
            uint64_t actual = DecoderFaultTest::allocated(*d) - staged + staging + maps;
            if (drafts) {
                reference::MtpConfig cfg;
                cfg.drafts = drafts;
                MtpDecoder head(*d, *f.store, cfg);
                actual += DecoderFaultTest::allocated(head);
            }
            require(budget == actual, "KV budget at context " + std::to_string(context) + " with " +
                    std::to_string(drafts) + " drafts: expected " + std::to_string(actual) + ", got " + std::to_string(budget));
        }
    };
    check(kContext, 0);
    check(kContext, kContext);  // Drafts extend past the window without making it tiered.
    check(kHot + 4, kHot);
    check(kHot + 5, kHot);
    check(65536, kHot);  // The selection caps both the block list and the inverse host map.
}

void check_lazy_staging(Fixture &f, const Expected &expected) {
    auto config = f.options();
    config.lazy_staging = true;
    ComputeError err;
    KvStagingLayout layout;
    require(kv_staging_layout(f.shape, config.max_cold_groups(), layout, err), err.format());
    MtpDecoder *head;
    auto d = f.decoder(config, head);
    require(!d->kv_stats()[5], "allocated deferred staging at open");
    // Committing the first cold group writes to disk but no query has read it yet.
    constexpr size_t first = kHot + 4;
    feed(*d, 0, first);
    const auto cold = save(*d);
    load(*d, cold);
    const auto before = d->kv_stats();
    require(before[1] && !before[2] && !before[5], "earlier than the first gather");
    for (int64_t i : {0, 1}) {
        require(DecoderFaultTest::fail_first_gather(*d, i), "missed a deferred host map allocation");
        require(d->kv_stats() == before && save(*d) == cold, "failed gather changed the cold prefix");
    }
    feed(*d, first, kPrefix - first);
    require(d->kv_stats()[2] && d->kv_stats()[5] == layout.device_bytes, "first cold query did not stage its rows");
    check_continues(*d, *head, expected, "retry after a deferred allocation failure");
    d->restart();
    require(!d->kv_stats()[1] && d->kv_stats()[5] == layout.device_bytes, "reset lost the shared staging allocation");

    // On a fresh restore MTP can be the first reader. Its speculative rows must not enlarge the workspace.
    d.reset();
    d = f.decoder(config, head);
    load(*d, expected.prefix);
    require(!d->kv_stats()[5], "restoring cold history allocated staging");
    check_drafts(head->draft(d->history(), kPrompt[kPrefix], nullptr), expected);
    require(d->kv_stats()[2] && d->kv_stats()[5] == layout.device_bytes, "wrong staging size after a draft");
    require(feed(*d, kPrefix, 1) == expected.next && save(*d) == expected.after, "main did not reuse draft staging");
}

// Fill the last context that never reads a cold group, the first that does, and one whose final commit
// evicts a group no query can ask for. Then draft past the end. The staging reserved at open has to be
// enough for the last query of either decoder. `d` has room to spare and gives the expected results.
void check_short_contexts(Fixture &f, Qwen4Decoder &d, MtpDecoder &head) {
    for (const uint32_t context : {kHot + 4, kHot + 5, kHot + 8}) {
        const auto where = "context " + std::to_string(context);
        const auto end = [&](Qwen4Decoder &full, MtpDecoder &draft) {
            Expected e;
            e.next = feed(full, 0, context);
            e.after = save(full);
            e.drafts = draft.draft(full.history(), kPrompt[context], nullptr);
            require(save(full) == e.after, where + ": speculative rows entered the state");
            return e;
        };
        d.restart();
        const auto expected = end(d, head);
        auto config = f.options();
        config.context = context;
        MtpDecoder *last;
        const auto small = f.decoder(config, last);
        require((small->kv_stats()[5] != 0) == (context > kHot + 4), where + ": wrong staging reservation");
        const auto actual = end(*small, *last);
        check_drafts(actual.drafts, expected);
        require(actual.next == expected.next && actual.after == expected.after, where + ": the sequence differs");
    }
}

// Damage every published group, then use the spill from each caller that attends over it.
void check_lost_spill(Qwen4Decoder &d, MtpDecoder &head, const Expected &e) {
    const off_t record = 16 * off_t{d.shape().kv_heads} * d.shape().head_dim + 4;
    const auto damage = [&] {
        load(d, e.prefix);
        each_spill([&](int fd, off_t size) {
            require(size % record == 0, "unexpected spill record size");
            for (off_t at = 0; at < size; at += record) {
                uint8_t byte;
                require(pread(fd, &byte, 1, at) == 1, "cannot read the spill");
                byte ^= 1;
                require(pwrite(fd, &byte, 1, at) == 1, "cannot damage the spill");
            }
        });
    };
    const auto stopped = [&](const char *caller) {
        refused([&] { feed(d, kPrefix, 1); }, "failed on an earlier token");
        refused([&] { d.state_size(); }, "failed");
        load(d, e.prefix);
        check_continues(d, head, e, caller);
    };
    // A failed read must keep step()'s promise to name the position, the layer and the stage.
    for (const uint32_t width : {1u, kForwardWidth}) {
        damage();
        const auto why = refused([&] { feed(d, kPrefix, width); }, "CRC32C mismatch");
        require(why.find("position 13, layer 2, stage encode") != std::string::npos, "no place in the error: " + why);
        stopped(width == 1 ? "step after a lost spill" : "forward after a lost spill");
    }
    damage();
    int next;
    DecodeTokenReport report;
    refused([&] { layer_prefill(d, kPrompt.data(), kPrompt.size(), 4ull << 20, next, report); }, "CRC32C mismatch");
    stopped("layer prefill after a lost spill");

    damage();
    refused([&] { save(d); }, "CRC32C mismatch");
    refused([&] { head.draft(d.history(), kPrompt[kPrefix], nullptr); }, "CRC32C mismatch");
    require(head.failed(), "a draft layer went on after a lost spill");
    refused([&] { feed(d, kPrefix, 1); }, "MTP failed");
    load(d, e.prefix);
    check_continues(d, head, e, "draft after a lost spill");
}

// Fail one allocation at a time. `total` is how many the operation makes undisturbed.
template <class F>
int64_t count_allocations(F call) {
    constexpr int64_t plenty = int64_t{1} << 40;
    allocations_left = plenty;
    call();
    const auto used = plenty - allocations_left;
    allocations_left = -1;
    return used;
}

template <class F>
bool fails_at(int64_t allocation, F call) {
    allocations_left = allocation;
    bool ok = false;
    try {
        ok = call();
    } catch (const std::exception &) {
    }
    const bool injected = allocations_left < 0;
    allocations_left = -1;
    if (allocation >= 0)
        require(injected == !ok, "operation result disagrees with allocation fault at " + std::to_string(allocation));
    return !ok;
}

void check_staging_preflight(Fixture &f, const Expected &e) {
    auto config = f.options();
    config.lazy_staging = true;
    MtpDecoder *head;
    auto d = f.decoder(config, head);
    std::string why;
    feed(*d, 0, kHot);
    const auto committed = save(*d);
    // A next token would complete the first cold group. Refusing the workspace must
    // leave the caller free to reject the entire pending block and try again.
    for (int64_t i : {0, 1}) {
        feed(*d, kHot, 3);
        const auto before = d->kv_stats();
        why.clear();
        require(fails_at(i, [&] { return d->prepare_kv_staging(why); }) && why.find("tiered KV workspace") != std::string::npos,
                "preflight did not report the failed allocation");
        require(d->position() == kHot + 3 && d->kv_stats() == before && !before[5], "failed preflight changed the pending block");
        require(d->rollback(0, why), why);
        require(save(*d) == committed, "failed preflight changed the committed prefix");
    }
    load(*d, e.prefix);
    require(!d->kv_stats()[5], "cold restore allocated staging before preflight");
    require(d->prepare_kv_staging(why), why);
    const auto ready = d->kv_stats();
    const auto allocations = count_allocations([&] { require(d->prepare_kv_staging(why), why); });
    require(ready[5] && !allocations && d->kv_stats() == ready, "repeated staging preflight changed an active workspace");
    check_continues(*d, *head, e, "preflight after a cold restore");
}

// A refused load leaves the live sequence of both decoders alone.
void check_load_memory(Qwen4Decoder &d, MtpDecoder &head, const Expected &e) {
    load(d, e.prefix);
    const auto loads = count_allocations([&] { load(d, e.block); });
    require(save(d) == e.block, "wrong loaded state");
    load(d, e.prefix);
    for (int64_t i = 0; i < loads; ++i) {
        require(fails_at(i, [&] { return load(d, e.block), true; }), "a load ignored a failed allocation");
        require(d.position() == kPrefix && save(d) == e.prefix, "a failed load changed the live sequence at allocation " + std::to_string(i));
    }
    check_continues(d, head, e, "continuation after failed loads");
}

// A routed batch whose slots were bound again is encoded a second time. Position 8 still attends to
// every group, so it needs no scores, yet one group is already cold. Reading that group must not
// become part of the retried batch, or the counters and a replayed trace disagree.
void check_rebuilt_batch(Fixture &f, Qwen4Decoder &d) {
    constexpr size_t start = 2 * kHot;
    for (const uint32_t width : {1u, 2u}) {
        Bytes state;
        uint64_t reads = 0;
        // Layer 0 follows no routed batch. Its turn is the undisturbed run.
        for (uint32_t layer = 0; layer < f.shape.qsa.size(); ++layer) {
            if (layer && !f.shape.qsa[layer]) continue;
            d.restart();
            feed(d, 0, start);
            std::string why;
            require(d.commit(why), why);
            unsigned rebuilt = 0;
            d.set_commit_hook([&](uint64_t, uint32_t routed, uint32_t attempt, const std::vector<ReadyExpertSlot> &slots) {
                if (routed + 1 != layer) return;
                if (attempt) {
                    ++rebuilt;
                    return;
                }
                const auto &b = f.stream->catalog().entry({0, routed, slots.front().expert_id})->blocks[0];
                ComputeError err;
                require(f.device->bind_f11_k_block(const_cast<DeviceBuffer &>(f.stream->slots()),
                                                   {slots.front().gate_up.weights_slice.offset_bytes, b.rows, b.k,
                                                    b.exception_base, b.exception_length},
                                                   f.stream->config().block_check, err), err.format());
            });
            const auto before = d.kv_stats()[2];
            feed(d, start, width);
            d.set_commit_hook({});
            const auto count = d.kv_stats()[2] - before;
            const auto after = save(d);
            require(rebuilt == (layer ? 1u : 0u), "the routed batch was not rebuilt once");
            if (!layer) state = after, reads = count;
            require(reads && count == reads, "a rebuilt batch read its cold groups again");
            require(after == state, "a rebuilt batch changed the state");
        }
    }
}

// Fail each allocation of the first eviction in turn, then allocations between the scores of a query and
// the submission that attends over its gathered rows. With two QSA layers (--write-kv-fixture) some fail
// after one layer has evicted and the other has not. An allocation that fails once the device has the
// batch leaves its completion unknown, which ends both the decoder and the search.
void check_step_memory(Fixture &f, const Expected &e) {
    std::unique_ptr<Qwen4Decoder> d;
    std::string why;
    const auto recovers = [&](const std::string &what) {
        refused([&] { feed(*d, 0, 1); }, "failed on an earlier token");
        try {
            d->restart();
        } catch (const std::exception &error) {
            require(std::string(error.what()).find("not reported") != std::string::npos, what + ": " + error.what());
            return false;
        }
        return true;
    };
    require(f.open(f.options(), d, why), why);
    require(d->kv_stats()[5] && !d->kv_stats()[1], "staging must be reserved before the first eviction");
    // Eight positions complete the first group outside the window of four.
    feed(*d, 0, 2 * kHot - 1);
    const auto full = save(*d);
    require(!d->kv_stats()[1], "an eviction came early");
    const auto &qsa = d->shape().qsa;
    const auto layers = std::count(qsa.begin(), qsa.end(), true);
    std::vector<bool> interrupted(layers);
    int64_t failed = 0;
    for (;; ++failed) {
        load(*d, full);
        feed(*d, 2 * kHot - 1, 1);
        why.clear();  // an exception leaves it alone, and the last failure's text would pass below
        if (!fails_at(failed, [&] { return d->commit(why); })) break;
        // The number of allocations per file varies across standard libraries.
        // Each earlier QSA layer has published exactly one group at this point.
        const auto published = d->kv_stats()[1];
        require(why.find("KV commit") != std::string::npos && published < interrupted.size(),
                "allocation failed outside the first eviction: " + why);
        interrupted[published] = true;
        require(recovers("eviction"), "a failed eviction left a submission pending");
    }
    require(layers && std::count(interrupted.begin(), interrupted.end(), true) == layers,
            "missed a layer while injecting first-eviction failures");
    const auto evicted = save(*d);
    require(d->kv_stats()[1] == uint64_t(layers), "not one eviction a layer");
    d->restart();
    feed(*d, 0, 2 * kHot);
    require(save(*d) == evicted, "a failed eviction changed the next sequence");

    MtpDecoder *head;
    d.reset();
    d = f.decoder(f.options(), head);
    // Selection and encoding can still allocate after the staging buffer is ready.
    for (failed = 0;; failed += 1 + failed / 8) {
        load(*d, e.prefix);
        d->set_device_fault([&](uint64_t, uint32_t layer) {
            if (layer == 2 && allocations_left < 0) allocations_left = failed;
            return false;
        });
        const bool lost = fails_at(-1, [&] { return feed(*d, kPrefix, 1), true; });
        d->set_device_fault({});
        // A device whose wait allocates nothing ends the search with a step that ran out of allocations to fail.
        if (!lost || !recovers("gather")) break;
    }
    require(failed > 2, "the gather allocated nothing");
}

// Replace the trace's descriptor by one that cannot be written, as a full disk would refuse it.
void stop_writes(const fs::path &path) {
    struct stat want, st;
    require(!stat(path.c_str(), &want), "missing trace");
    const int readonly = open("/dev/null", O_RDONLY);
    require(readonly >= 0, "cannot open /dev/null");
    unsigned found = 0;
    for (int fd = 3; fd < 1024; ++fd) {
        if (fstat(fd, &st) || st.st_ino != want.st_ino || st.st_dev != want.st_dev) continue;
        require(dup2(readonly, fd) == fd, "cannot replace the trace descriptor");
        ++found;
    }
    close(readonly);
    require(found == 1, "the trace is not open once");
}

void check_trace(Fixture &f, const Expected &e) {
    const auto path = [&](int i) { return fs::path(f.dir) / ("trace-" + std::to_string(i)); };
    auto config = f.options();
    config.kv_trace = std::make_shared<KvTrace>(path(0));
    MtpDecoder *head;
    auto d = f.decoder(config, head);
    config.kv_trace.reset();
    // Both calls have replaced the sequence when they reach their trace event. The trace ends
    // without its trailer, and neither decoder of the pair may write to it again.
    feed(*d, 0, 1);
    stop_writes(path(0));
    d->restart();
    require(!d->position(), "a restart kept its sequence");
    feed(*d, 0, 2);
    std::string why;
    require(d->commit(why), why);
    head->draft(d->history(), kPrompt[2], nullptr);
    load(*d, e.prefix);
    check_continues(*d, *head, e, "restart without its trace");

    DecoderFaultTest::trace(*d, std::make_shared<KvTrace>(path(1)));
    stop_writes(path(1));
    load(*d, e.prefix);
    check_continues(*d, *head, e, "load without its trace");

    // Inside a step the selection is lost, so the step fails once. Recovery must not fail as well.
    for (const bool reload : {true, false}) {
        load(*d, e.prefix);
        const auto file = path(2 + reload);
        DecoderFaultTest::trace(*d, std::make_shared<KvTrace>(file));
        stop_writes(file);
        refused([&] { feed(*d, kPrefix, 1); }, "KV trace");
        refused([&] { feed(*d, kPrefix, 1); }, "failed on an earlier token");
        if (!reload) d->restart();
        load(*d, e.prefix);
        check_continues(*d, *head, e, "recovery from a failed trace");
    }
    for (int i = 0; i < 4; ++i) {
        std::ifstream file(path(i));
        const std::string text{std::istreambuf_iterator<char>(file), {}};
        require(text.find("[\"end\"") == std::string::npos, "an incomplete trace has a trailer");
    }
}

// The device may still read the staged groups. No later call may gather over them.
void check_uncertain(Qwen4Decoder &d, MtpDecoder &head, const Expected &e) {
    load(d, e.prefix);
    unsigned batches = 0;
    d.set_wait_fault([&](uint64_t, uint32_t layer) { return layer != 2 || ++batches != 2; });
    refused([&] { feed(d, kPrefix, 1); }, "completion was not reported");
    const auto stats = d.kv_stats();
    refused([&] { feed(d, kPrefix, 1); }, "failed on an earlier token");
    refused([&] { head.draft(d.history(), kPrompt[kPrefix], nullptr); }, "");
    refused([&] { load(d, e.prefix); }, "not reported");
    refused([&] { d.restart(); }, "not reported");
    refused([&] { head.draft(d.history(), kPrompt[kPrefix], nullptr); }, "");
    require(d.kv_stats()[2] == stats[2], "a call gathered into staging the device may still read");
}

void set(const char *name, const std::string &value) { require(!setenv(name, value.c_str(), 1), "setenv"); }

void check_api(const Fixture &f) {
    const auto open = [&](std::string &why) {
        char error[1024] = {};
        auto *m = stbl_open(f.ckpt.c_str(), kContext, 0, error, sizeof error);
        why = error;
        return m;
    };
    set("STBL_METAL_ROOT", f.root);
    set("STBL_METAL_ANY_SHAPE", "1");
    set("STBL_METAL_KV_DIR", f.dir);
    std::string why;
    for (const char *hot : {"6", "-4", "+4", "4 ", "00", "4k", "1073741828", "4294967300"}) {
        set("STBL_METAL_KV_HOT", hot);
        require(!open(why) && why.find("STBL_METAL_KV_HOT") != std::string::npos, std::string("accepted a window of ") + hot);
    }
    set("STBL_METAL_KV_HOT", std::to_string(kHot));
    std::ofstream(fs::path(f.dir) / "file") << "x";
    for (const auto &dir : {f.dir + "/missing", f.dir + "/file"}) {
        set("STBL_METAL_KV_DIR", dir);
        require(!open(why) && why.find("STBL_METAL_KV_DIR") != std::string::npos, "accepted the scratch directory " + dir);
    }

    // A relative directory names the place it had at open, wherever the process goes afterwards.
    const auto before = fs::current_path();
    fs::current_path(f.dir);
    set("STBL_METAL_KV_DIR", "relative");
    fs::create_directory("relative");
    const auto trace = fs::path(f.dir) / "api-trace";
    set("STBL_METAL_KV_TRACE", trace.string());
    stbl_model *m = open(why);
    unsetenv("STBL_METAL_KV_TRACE");
    fs::current_path(before);
    require(m, why);
    const std::unique_ptr<stbl_model, void (*)(stbl_model *)> owner(m, stbl_close);
    const auto ok = [&](int64_t result, const char *what) { require(result >= 0, std::string(what) + ": " + stbl_error(m)); };
    uint64_t stats[9] = {};
    require(stbl_metal_kv_stats(m, stats, 5) < 0 && !stats[0], "short KV statistics buffer accepted");
    stats[6] = 42;
    ok(stbl_metal_kv_stats(m, stats, 6), "KV statistics before prefill");
    require(stats[0] == kHot && !stats[1] && !stats[2] && !stats[3] && stats[4] && stats[5] && stats[6] == 42,
            "wrong initial KV statistics or write beyond buffer");
    ok(stbl_prefill(m, kPrompt.data(), kPrefix, nullptr), "prefill with a relative scratch directory");
    stats[8] = 77;
    ok(stbl_metal_kv_stats(m, stats, 9), "timed KV statistics");
    require(stats[1] && stats[2] && stats[3] && stats[6] && stats[7] && stats[8] == 77, "missing KV store timings");
    // A reset cannot return an error, so its trace must not leave one that a caller would report.
    stop_writes(trace);
    const std::string last = stbl_error(m);  // of the refused statistics call
    stbl_reset(m);
    require(!stbl_pos(m) && last == stbl_error(m), std::string("a reset reported its trace: ") + stbl_error(m));
    ok(stbl_prefill(m, kPrompt.data(), kPrefix, nullptr), "prefill after a lost trace");
}

}  // namespace

int main(int argc, char **argv) {
    unsetenv("STBL_METAL_KV_POLICY");
    fs::path scratch;
    int status = 1;
    try {
        require(argc == 3, "usage: test_tiered_decoder STBL_ROOT CKPT");
        const auto *tmp = std::getenv("TMPDIR");
        auto name = std::string(tmp && *tmp ? tmp : "/tmp") + "/stbl-tiered-decoder.XXXXXX";
        require(mkdtemp(name.data()), "cannot create a scratch directory");
        scratch = name;
        {
            Fixture f(fs::absolute(argv[1]), fs::absolute(argv[2]), scratch);
            check_open(f);
            check_budget(f);
            MtpDecoder *head;
            auto d = f.decoder(f.options(), head);
            const auto expected = run(*d, *head);
            check_lost_spill(*d, *head, expected);
            check_load_memory(*d, *head, expected);
            check_rebuilt_batch(f, *d);
            check_short_contexts(f, *d, *head);
            check_trace(f, expected);
            check_uncertain(*d, *head, expected);
            d.reset();
            check_lazy_staging(f, expected);
            check_staging_preflight(f, expected);
            check_step_memory(f, expected);
            check_api(f);
        }
        std::cout << "PASS tiered decoder settings, lost spill data, failed allocations, lost traces and an uncertain gather\n";
        status = 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << e.what() << '\n';
    }
    if (!scratch.empty()) {
        std::error_code ignored;
        fs::remove_all(scratch, ignored);
    }
    return status;
}
