// Only allocation is simulated. The converters, file reads, verification and publication use the real store.
#include "models/qwen4_moe/metal/decode_weights.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace stbl::metal::compute {

struct DeviceBuffer::Impl { std::vector<uint8_t> data; };
DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer &&) noexcept = default;
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&) noexcept = default;
uint64_t DeviceBuffer::bytes() const { return impl_ ? impl_->data.size() : 0; }
void *DeviceBuffer::contents() const { return impl_ ? impl_->data.data() : nullptr; }

struct Dispatcher::Impl {};
Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;
bool Dispatcher::create(const std::string &, const std::string &, std::unique_ptr<Dispatcher> &out, ComputeError &) {
    out.reset(new Dispatcher(std::make_unique<Impl>()));
    return true;
}
bool Dispatcher::alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &) const {
    out.impl_ = std::make_unique<DeviceBuffer::Impl>();
    out.impl_->data.resize(bytes);
    return true;
}

}  // namespace stbl::metal::compute

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;
namespace weights = stbl::metal::weights;

static ModelShape small_shape() {
    ModelShape s;
    s.qsa = {true, false};
    s.ple_layer = 1;
    s.hidden = s.inter = s.shared_inter = 512;
    s.vocab = 32;
    s.experts = 2;
    s.top_k = 1;
    s.streams = 4;
    s.lowrank = 32;
    s.key_heads = s.kv_heads = 1;
    s.value_heads = 4;  // The packed in_proj_a and in_proj_b matrices need complete groups of four rows.
    s.heads = s.index_heads = 2;
    s.linear_dim = s.head_dim = s.index_dim = 32;
    s.ngram_parts = 2;
    s.ngram_rows = 128;
    return s;
}

static void check_staged_moe(const Dispatcher &d) {
    // The file fixture has only two experts. Use a complete 32-row router for the sublayer.
    DecodeWeights staged;
    const MoeSublayerShape shape{{512, 512, 32, 1}, 512};
    const std::string prefix = "model.language_model.layers.1.mlp.";
    ComputeError err;
    auto add = [&](const char *name, size_t rows, uint16_t word) {
        auto &b = staged.resident[prefix + name];
        assert(d.alloc_shared(rows * 512 * 2, b, err));
        std::fill_n(static_cast<uint16_t *>(b.contents()), rows * 512, word);
    };
    add("gate.weight", 32, 0x3f01);
    add("shared_expert.gate_proj.weight", 512, 0x3f02);
    add("shared_expert.up_proj.weight", 512, 0x3f03);
    add("shared_expert.down_proj.weight", 512, 0x3f04);
    LayerResidents result;
    assert(!take_layer_residents(staged, prefix, 1, shape, result, err) && err.field == "residents");
    add("shared_expert_gate.weight", 2, 0x3f05);
    assert(!take_layer_residents(staged, prefix, 1, shape, result, err) && err.field == "residents");
    add("shared_expert_gate.weight", 1, 0x7fc1);
    assert(!take_layer_residents(staged, prefix, 1, shape, result, err) && err.field == "nonfinite");
    assert(staged.resident.size() == 5);
    add("shared_expert_gate.weight", 1, 0x8000);
    assert(take_layer_residents(staged, prefix, 1, shape, result, err));
    assert(staged.resident.empty() && result.store_bytes_read == 0 && result.layer == 1);
    assert(result.router == std::vector<uint16_t>(32 * 512, 0x3f01));
    std::vector<uint16_t> gate_up(512 * 512, 0x3f02);
    gate_up.resize(2 * 512 * 512, 0x3f03);
    assert(result.shared_gate_up == gate_up && result.shared_down == std::vector<uint16_t>(512 * 512, 0x3f04));
    std::vector<uint16_t> gate_row(512, 0x8000);
    gate_row.resize(kSharedGateRows * 512, 0);
    assert(result.gate_row == gate_row);
}

int main(int argc, char **argv) try {
    const auto shape = small_shape();
    const auto inventory = decode_tensors(shape);
    if (argc == 1) {
        auto tensors = inventory;
        const auto draft = mtp_tensors(shape);
        tensors.insert(tensors.end(), draft.begin(), draft.end());
        for (const auto &t : tensors) {
            std::cout << t.name << (t.kind == WeightKind::kHash ? " I64" : " BF16");
            for (auto n : t.shape) std::cout << ' ' << n;
            std::cout << '\n';
        }
        return 0;
    }
    assert(argc == 3);
    const std::string path = argv[1], fault = argv[2];
    weights::Error e;
    std::unique_ptr<weights::WeightStore> store;
    if (!weights::WeightStore::open(path, {path + ".f11", path + ".f11res"},
                                    weights::qwen4_moe_registry_spec(), store, e))
        throw std::runtime_error(e.format());
    if (!store->use_uncached_reads(e)) throw std::runtime_error(e.format());
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    assert(Dispatcher::create("", "", d, err));
    DecodeWeights out;
    out.mult[0] = -17;
    assert(!stage_decode_weights(*d, *store, out, err) && err.field == "config");
    const bool ok = stage_decode_fixture(*d, *store, shape, out, err);
    if (fault == "clean" || fault == "mtp_nonfinite") {
        assert(ok);
        MtpWeights mtp;
        if (fault == "mtp_nonfinite") {
            assert(!stage_mtp_weights(*d, *store, shape, mtp, err) && err.field == "nonfinite");
            assert(mtp.resident.empty());
            return 0;
        }
        assert(stage_mtp_weights(*d, *store, shape, mtp, err) && mtp.resident.size() == 29);
        for (const auto &t : mtp_tensors(shape)) {
            if (t.kind == WeightKind::kExpert) continue;
            weights::SourceTensorDescriptor desc;
            assert(store->locate_source(t.name, desc, e));
            const auto &buf = mtp.resident.at(t.name);
            std::vector<uint8_t> raw(desc.source_range.length);
            assert(store->read_into(desc.source_range, raw.data(), raw.size(), e));
            assert(buf.bytes() == raw.size() && !memcmp(raw.data(), buf.contents(), raw.size()));
        }
        auto wrong = shape;
        wrong.index_dim *= 2;
        assert(!stage_mtp_weights(*d, *store, wrong, mtp, err) && err.field == "source_shape");
        assert(mtp.resident.size() == 29);
    }
    if (fault != "clean") {
        if (ok || err.field != fault) throw std::runtime_error("expected " + fault + ", got " + err.format());
        assert(out.mult[0] == -17 && out.resident.empty() && out.ngrams.empty());
        return 0;
    }
    if (!ok) throw std::runtime_error(err.format());
    check_staged_moe(*d);
    assert(out.shape.qsa == shape.qsa && out.ngrams.size() == 2);
    assert(out.mult[0] == 3 && out.mult[1] == 5 && out.mult[2] == 7);
    for (size_t i = 0; i < 16; ++i) assert(out.sizes[i] == 16 && out.offsets[i] == int64_t(i * 16));
    size_t residents = 0, shards = 0;
    for (const auto &t : inventory) {
        weights::SourceTensorDescriptor desc;
        assert(store->locate_source(t.name, desc, e));
        const auto &src = desc.source_range;
        if (t.kind == WeightKind::kEmbedding || t.kind == WeightKind::kNgram) {
            const auto &range = t.kind == WeightKind::kEmbedding ? out.embedding : out.ngrams.at(shards++);
            assert(range.file_id == src.file_id && range.offset == src.offset && range.length == src.length);
        } else if (t.kind == WeightKind::kResident || t.kind == WeightKind::kRaw) {
            const auto &buf = out.resident.at(t.name);
            std::vector<uint8_t> raw(src.length);
            assert(store->read_into(src, raw.data(), raw.size(), e));
            assert(buf.bytes() == raw.size() && !memcmp(buf.contents(), raw.data(), raw.size()));
            ++residents;
        }
    }
    assert(out.resident.size() == residents && shards == 2);
    // A late failure must leave a previously published allocation alive.
    auto *head = out.resident.at("lm_head.weight").contents();
    auto wrong = shape;
    ++wrong.ngram_rows;
    assert(!stage_decode_fixture(*d, *store, wrong, out, err) && err.field == "source_shape");
    assert(out.resident.at("lm_head.weight").contents() == head && out.offsets.back() == 240);
    DeviceBuffer buf;
    DecodeTensor raw{"lm_head.weight", WeightKind::kExpert, {32, 512}};
    assert(!stage_resident(*d, *store, raw, buf, err) && err.field == "kind");
    raw.kind = WeightKind::kResident;
    assert(!stage_resident(*d, *store, raw, buf, err) && err.field == "locate_resident");
    std::cout << "PASS full fixture staging, " << residents << " resident tensors\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
