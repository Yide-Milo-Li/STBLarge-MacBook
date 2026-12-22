#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/gpu_routing.h"

namespace qwen4_routing_test {

using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::compute;

using Packet = std::vector<uint32_t>;

struct Case {
    std::string name;
    GpuRoutingShape shape;
    std::vector<uint16_t> logits;
    int rejected = -1;
};

inline std::vector<Case> cases() {
    std::vector<Case> all;
    const auto &q = kQwen4RoutedShape;
    for (uint32_t width = 1; width <= kForwardWidth; ++width) {
        const GpuRoutingShape s{width, q.num_experts, q.top_k};
        const size_t n = width * s.experts;
        all.push_back({"random", s, make_dense_bf16_vec(n, 100 + width, 4.0f)});
        all.push_back({"equal", s, std::vector<uint16_t>(n, 0x3f80)});
        std::vector<uint16_t> zeros(n);
        for (size_t i = 0; i < n; ++i) zeros[i] = (i & 1) ? 0x8000 : 0;
        all.push_back({"signed-zero", s, zeros});

        // The first increases the union by K every time. The second
        // reuses half the ranks and changes the rank of a shared expert.
        for (uint32_t step : {s.k, s.k / 2}) {
            std::vector<uint16_t> x(n, f32_to_bf16_rne(-16.0f));
            for (uint32_t j = 0; j < width; ++j)
                for (uint32_t r = 0; r < s.k; ++r)
                    x[j * s.experts + j * step + r] = f32_to_bf16_rne(float(r));
            all.push_back({step == s.k ? "disjoint" : "overlap", s, x});
        }

        std::vector<uint16_t> tied(n, f32_to_bf16_rne(-4.0f));
        for (uint32_t j = 0; j < width; ++j) {
            auto *row = tied.data() + j * s.experts;
            for (uint32_t e : {4u, 31u, 32u, 65u, 225u}) row[e] = 0x4000;
            for (uint32_t e : {0u, 1u, 33u, 64u, 128u, 255u}) row[e] = 0x3f80;
        }
        all.push_back({"ties-inside-and-at-cut", s, tied});

        // A normal, a subnormal, then a zero after exp. A logit sort
        // would choose the high ID at -110 instead of a lower zero.
        std::vector<uint16_t> tiny(n, f32_to_bf16_rne(-128.0f));
        for (uint32_t j = 0; j < width; ++j) {
            auto *row = tiny.data() + j * s.experts;
            row[254] = 0;
            row[31] = f32_to_bf16_rne(-87.0f);
            row[32] = f32_to_bf16_rne(-90.0f);
            row[224] = f32_to_bf16_rne(-110.0f);
        }
        all.push_back({"underflow", s, tiny});

        for (uint16_t bad : {0x7f80, 0xff80, 0x7fc1, 0xff81}) {
            auto x = zeros;
            const uint32_t col = bad == 0x7fc1 ? width / 2 : width - 1;
            x[(col + 1) * s.experts - 1] = bad;
            if (col + 1 < width) x.back() = 0x7f80;
            all.push_back({"nonfinite-" + std::to_string(bad), s, x, int(col)});
        }
    }

    for (uint32_t k = 1; k <= kMaxRoutedExperts; ++k) {
        for (uint32_t experts : {32u, 96u, 512u, 1024u}) {
            const GpuRoutingShape s{3, experts, k};
            auto x = make_dense_bf16_vec(3 * experts, 77 + k, 8.0f);
            x[experts - 1] = 0x7f7f;
            x[0] = 0xff7f;
            std::fill(x.begin() + experts, x.begin() + 2 * experts, 0u);
            all.push_back({"shape", s, x});
        }
    }
    return all;
}

// Populate the reference packet from the decoder's actual group/pair
// mapping. Never index host memory using a slot supplied by the device.
inline Packet reference(const Case &test) {
    const auto s = test.shape;
    if (!s.valid() || test.logits.size() != s.columns * s.experts)
        throw std::runtime_error("invalid test shape");
    RoutedShape model = kQwen4RoutedShape;
    model.num_experts = s.experts;
    model.top_k = s.k;
    RouteSelection routes[kForwardWidth];
    ComputeError err;
    for (uint32_t j = 0; j < s.columns; ++j) {
        if (!select_routes(test.logits.data() + j * s.experts, model, routes[j], nullptr, err)) {
            if (int(j) != test.rejected || err.field != "logits") throw std::runtime_error(err.format());
            return {kGpuRouteRejected | j};
        }
    }
    if (test.rejected >= 0) throw std::runtime_error("CPU accepted nonfinite logits");
    auto groups = forward_routes(routes, s.columns);
    Packet expected(s.packet_words());
    expected[0] = uint32_t(groups.size());
    for (uint32_t slot = 0; slot < groups.size(); ++slot) {
        expected[1 + slot] = groups[slot].id;
        for (const auto &pair : groups[slot].pairs) {
            size_t at = 1 + s.pairs() + 2 * (pair.column * s.k + pair.rank);
            expected[at] = slot;
            expected[at + 1] = f32_bits(routes[pair.column].weights[pair.rank]);
        }
    }
    return expected;
}

}  // namespace qwen4_routing_test
