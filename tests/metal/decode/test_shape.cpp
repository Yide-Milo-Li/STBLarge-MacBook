#include "models/qwen4_moe/metal/model_shape.h"
#include "metal/compute/validate.h"
#include <cstring>
#include "core/f11_format.h"

#include <cassert>
#include <iostream>
#include <set>

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::compute;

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

int main(int argc, char **argv) {
    assert(argc == 2);
    test_bindings();
    CkptMeta g;
    std::string why;
    assert(g.open(argv[1], why));
    ModelShape s;
    ComputeError err;
    assert(model_shape(g, s, err));
    assert(s.ple_layer == 1 && s.qsa.size() == 40 && s.lowrank == 256);
    assert(s.eps == 1e-6f && s.rope_theta == 10000000 && s.rotary_dim == 64);
    for (size_t i = 0; i < s.qsa.size(); ++i) assert(s.qsa[i] == (i % 4 == 3));
    std::set<std::string> names;
    for (const auto &t : decode_tensors(s)) {
        assert(names.insert(t.name).second);
        std::cout << t.name << (t.kind == WeightKind::kHash ? " I64" : " BF16");
        for (auto n : t.shape) std::cout << ' ' << n;
        std::cout << '\n';
    }
    assert(names.size() == 1102);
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
