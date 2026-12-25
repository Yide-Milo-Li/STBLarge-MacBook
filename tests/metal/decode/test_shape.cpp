#include "models/qwen4_moe/metal/model_shape.h"
#include "models/qwen4_moe/metal/draft_config.h"
#include "models/qwen4_moe/metal/expert_stream.h"
#include "metal/compute/validate.h"
#include <cstring>
#include "core/f11_format.h"

#include <cassert>
#include <iostream>
#include <set>

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::compute;

static void test_capacity() {
    DeviceCapabilities caps;
    caps.name = "Apple M5 Pro";
    caps.has_unified_memory = true;
    caps.max_buffer_length_bytes = 30150672384ULL;
    assert(expert_capacity(caps, 1024, 0, 10240) == 4608);
    assert(expert_capacity(caps, 8192, 0, 10496) == 4608);
    for (uint64_t total : {10240, 10496}) {  // MTP off and on
        assert(expert_capacity(caps, 16384, 0, total) == 4608);
        assert(expert_capacity(caps, 16385, 0, total) == 3840);
        assert(expert_capacity(caps, 32768, 0, total) == 3840);
        assert(expert_capacity(caps, 65536, 0, total) == 3840);
        assert(expert_capacity(caps, 32768, 4096, total) == 4096);
    }
    assert(expert_capacity(caps, 16384, 0, 160) == 160);
    assert(expert_capacity(caps, 8192, 5120, 10496) == 5120);
    assert(expert_capacity(caps, 8192, 4096, 10496) == 4096);
    assert(expert_capacity(caps, 32768, 5120, 10496) == 5120);
    assert(expert_capacity(caps, 32768, 2048, 10240) == 2048);
    assert(expert_capacity(caps, 32768, 0, 160) == 160);
    assert(expert_capacity(caps, 32768, 20000, 10496) == 10496);
    caps.has_unified_memory = false;
    assert(expert_capacity(caps, 8192, 0, 10240) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10240) == 5120);
    caps.has_unified_memory = true;
    caps.max_buffer_length_bytes *= 2;
    assert(expert_capacity(caps, 8192, 0, 10496) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10496) == 5120);
    caps.max_buffer_length_bytes /= 2;
    caps.name = "other";
    assert(expert_capacity(caps, 8192, 0, 10240) == 5120);
    assert(expert_capacity(caps, 32768, 0, 10240) == 5120);
}

static void test_bf16_metadata() {
    const DecodeTensor t{"projection", WeightKind::kExpert, {2, 8, 512}};
    stbl::metal::weights::SourceTensorInfo a;
    a.name = t.name;
    a.rank = 3;
    a.experts = 2;
    a.rows = 8;
    a.k = 512;
    a.nbytes = 2 * 8 * 512 * 2;
    a.dtype = DT_BF16;
    ComputeError err;
    assert(check_tensor(t, a, err));
    // Isolate each metadata check, including rank with a valid trailing matrix.
    auto reject = [&](auto field, auto value) {
        auto bad = a;
        bad.*field = value;
        assert(!check_tensor(t, bad, err) && err.field == "source_shape");
    };
    using Info = decltype(a);
    reject(&Info::dtype, ~0u);
    reject(&Info::nbytes, a.nbytes - 2);
    reject(&Info::experts, 1);
    reject(&Info::rows, 4);
    reject(&Info::k, 256);
    auto matrix = a;
    matrix.rank = 2;
    matrix.rows = 2;
    assert(!check_tensor(t, matrix, err) && err.field == "source_shape");
}

static void test_bindings() {
    F11KBindingTable table;
    ComputeError err;
    const uint64_t span = f11::expert_block_bytes(4, 512);
    for (int i = 6856; i >= 0; --i)
        assert(table.insert_validated({i * span, 4, 512, 0, 0}, err));
    F11KBindingToken token;
    assert(table.match({1, 6857 * span, span, span}, 4, 512, 0, 0, err, &token));
    // This range cuts into both neighbors but ends before the third block.
    table.erase_overlapping({span / 2, 4, 512, 0, 0});
    assert(table.size() == 6855 && !table.has_token(span, token, err));
    assert(table.match({1, 6857 * span, 2 * span, span}, 4, 512, 0, 0, err));
    assert(table.insert_validated({span, 4, 512, 0, 0}, err));
    assert(!table.has_token(span, token, err));
    table.erase_overlapping({span + 1, 0, 0, 0, 0});
    assert(table.size() == 6855);
}

static void test_retry_setting() {
    const char *name = "STBL_DRAFT_RETRY";
    const auto retry = [&](const char *value) {
        assert(!(value ? setenv(name, value, 1) : unsetenv(name)));
        return draft_config(0).rule.retry;
    };
    assert(!retry(nullptr) && !retry("") && !retry("0") && retry("1"));
    for (const char *bad : {"2", "-1", "01", "1 ", "on"}) {
        try {
            retry(bad);
            assert(false);
        } catch (const std::invalid_argument &e) {
            assert(e.what() == std::string("invalid ") + name);
        }
    }
    unsetenv(name);
}

int main(int argc, char **argv) {
    assert(argc == 2 || argc == 3);
    test_bindings();
    test_bf16_metadata();
    test_capacity();
    test_retry_setting();
    CkptMeta g;
    std::string why;
    assert(g.open(argv[1], why));
    ModelShape s;
    ComputeError err;
    assert(model_shape(g, s, err));
    if (argc == 3) {
        assert(std::string(argv[2]) == "--mtp");
        std::set<std::string> names;
        uint32_t experts = 0;
        for (const auto &t : mtp_tensors(s)) {
            assert(t.name.rfind("mtp.", 0) == 0 && names.insert(t.name).second);
            assert(t.kind == WeightKind::kRaw || t.kind == WeightKind::kExpert);
            if (t.kind == WeightKind::kExpert) ++experts;
            std::cout << t.name << " BF16";
            for (auto n : t.shape) std::cout << ' ' << n;
            std::cout << '\n';
        }
        assert(names.size() == 31 && experts == 2);
        const auto b = draft_bytes(s, 4374528, s.vocab);
        assert(b.step == 141637120.0 + 1017118720.0 && b.slope == 40.0 * 8 * 4374528);
        const auto fewer = draft_bytes(s, 4374528, 8192);
        assert(fewer.fixed == b.fixed && fewer.step == 141637120.0 + 8192 * 4096);
        // The output head stays out of the forward's fixed part, as on CUDA.
        auto wide = s;
        wide.vocab *= 2;
        assert(draft_bytes(wide, 4374528, 8192).fixed == b.fixed);
        const auto price = b.price(1e9);
        assert(price.fixed == b.fixed / 1e9 && price.slope == b.slope / 1e9 && price.draft == b.step / 1e9);
        return 0;
    }
    assert(s.ple_layer == 1 && s.qsa.size() == 40 && s.lowrank == 256);
    assert(s.eps == 1e-6f && s.rope_theta == 10000000 && s.rotary_dim == 64);
    for (size_t i = 0; i < s.qsa.size(); ++i) assert(s.qsa[i] == (i % 4 == 3));
    std::set<std::string> names;
    size_t output_projections = 0;
    for (const auto &t : decode_tensors(s)) {
        assert(names.insert(t.name).second);
        if (t.name.find(".self_attn.o_proj.weight") != std::string::npos) {
            assert(t.kind == WeightKind::kResident);
            ++output_projections;
        }
        std::cout << t.name << (t.kind == WeightKind::kHash ? " I64" : " BF16");
        for (auto n : t.shape) std::cout << ' ' << n;
        std::cout << '\n';
    }
    assert(names.size() == 1102 && output_projections == 10);
    stbl::metal::weights::SourceTensorInfo a;
    a.name = "hash";
    a.rank = 1;
    a.vector_length = 3;
    a.nbytes = 24;
    const DecodeTensor hash{"hash", WeightKind::kHash, {3}};
    assert(!check_tensor(hash, a, err));
    a.is_i64 = true;
    assert(check_tensor(hash, a, err));
    a.vector_length = 4;
    assert(!check_tensor(hash, a, err));
    for (const auto &item : g.kv) {
        auto bad = g;
        bad.kv[item.first] = {item.first == "eos_token_id" ? "248320" : "0"};
        assert(!model_shape(bad, s, err));
    }
    for (auto key : {"rms_norm_eps", "rope_parameters.rope_theta", "rope_parameters.partial_rotary_factor"}) {
        for (auto value : {"nan", "inf", "-1"}) {
            auto bad = g;
            bad.kv[key] = {value};
            assert(!model_shape(bad, s, err) && err.message == "invalid rotary parameters or normalization epsilon");
        }
    }
    for (auto ids : {std::vector<std::string>{"1"}, {"41"}, {"2", "3"}}) {
        auto bad = g;
        bad.kv["ple_layer_ids"] = ids;
        assert(!model_shape(bad, s, err));
    }
    g.kv["layer_types"][1] = "full_attention";
    assert(!model_shape(g, s, err));
    g.kv["layer_types"][1] = "linear_attention";
    g.kv["layer_types"][7] = "unknown";
    assert(!model_shape(g, s, err) && s.qsa.empty());
    std::cerr << "PASS shape, tensor inventory and binding index\n";
}
