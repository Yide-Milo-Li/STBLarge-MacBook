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
    uint32_t rejection = 0;  // the whole status word, or zero for a routed window
};

inline std::vector<Case> cases() {
    std::vector<Case> all;
    const auto &q = kQwen4RoutedShape;
    for (uint32_t width = 1; width <= kForwardWidth; ++width) {
        const GpuRoutingShape s{width, q.num_experts, q.top_k};
        const size_t n = width * s.experts;
        all.push_back({"random", s, make_dense_bf16_vec(n, 100 + width, 4.0f)});
        all.push_back({"equal", s, std::vector<uint16_t>(n, 0x3f80)});
        // Subnormal logits read as zero on a flushing device. exp gives 1 either way.
        std::vector<uint16_t> zeros(n);
        for (size_t i = 0; i < n; ++i) zeros[i] = uint16_t((i & 1) << 15 | ((i >> 1) & 1));
        all.push_back({"signed-zero-and-subnormal", s, zeros});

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

        // The widest accepted span, with ranks taken at the limit itself.
        std::vector<uint16_t> wide(n, f32_to_bf16_rne(-80.0f));
        for (uint32_t j = 0; j < width; ++j) {
            auto *row = wide.data() + j * s.experts;
            row[254] = 0;
            row[31] = f32_to_bf16_rne(-79.5f);
            row[224] = f32_to_bf16_rne(-79.0f);
        }
        all.push_back({"widest-span", s, wide});

        // One BF16 step past the limit, then a normal, a subnormal and a
        // zero after exp, then a difference that overflows. The deciding
        // expert is outside the top K and in the middle of its lane's scan.
        // A later position fails for another reason.
        const uint32_t mid = width / 2;
        for (float low : {-80.5f, -87.0f, -90.0f, -110.0f, -3.0e38f}) {
            auto x = wide;
            auto *row = x.data() + mid * s.experts;
            row[97] = f32_to_bf16_rne(low);
            if (low < -1.0e38f) row[254] = 0x7f7f;
            if (mid + 1 < width) x.back() = 0x7f80;
            all.push_back({"underflow" + std::to_string(int(std::max(low, -999.0f))), s, x,
                           kGpuRouteRejected | kGpuRouteUnderflow | mid});
        }

        // A nonfinite logit takes precedence over the span of its position.
        for (uint16_t bad : {0x7f80, 0xff80, 0x7fc1, 0xff81}) {
            auto x = zeros;
            const uint32_t col = bad == 0x7fc1 ? mid : width - 1;
            x[(col + 1) * s.experts - 1] = bad;
            x[(col + 1) * s.experts - 2] = 0xff7f;
            if (col + 1 < width) x.back() = 0x7f80;
            all.push_back({"nonfinite-" + std::to_string(bad), s, x, kGpuRouteRejected | col});
        }
    }

    for (uint32_t k = 1; k <= kMaxRoutedExperts; ++k) {
        for (uint32_t experts : {32u, 96u, 512u, 1024u}) {
            const GpuRoutingShape s{3, experts, k};
            auto x = make_dense_bf16_vec(3 * experts, 77 + k, 8.0f);
            x[experts - 1] = f32_to_bf16_rne(40.0f);
            x[0] = f32_to_bf16_rne(-40.0f);
            std::fill(x.begin() + experts, x.begin() + 2 * experts, 0u);
            all.push_back({"shape", s, x});
        }
    }
    // A, B, A must reuse A's first slot even though the previous row only used B.
    std::vector<uint16_t> revisit(3 * 32, 0);
    for (uint32_t i : {17u, 32u + 8u, 64u + 17u}) revisit[i] = 0x3f80;
    all.push_back({"revisit", {3, 32, 1}, revisit});
    return all;
}

// Populate the reference packet from the decoder's actual group/pair
// mapping. Never index host memory using a slot supplied by the device.
// select_routes itself accepts any finite logits. The span check here is
// the GPU path's extra refusal, on the same FP32 difference exp receives.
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
        const uint16_t *row = test.logits.data() + j * s.experts;
        uint32_t rejection = 0;
        if (!select_routes(row, model, routes[j], nullptr, err)) {
            if (err.field != "logits") throw std::runtime_error(err.format());
            rejection = kGpuRouteRejected | j;
        } else {
            float low = bf16_to_f32(row[0]), high = low;
            for (uint32_t e = 1; e < s.experts; ++e) {
                low = std::min(low, bf16_to_f32(row[e]));
                high = std::max(high, bf16_to_f32(row[e]));
            }
            if (low - high < kGpuRoutingMinExpArg) rejection = kGpuRouteRejected | kGpuRouteUnderflow | j;
        }
        if (rejection) {
            if (rejection != test.rejection) throw std::runtime_error(test.name + " has the wrong rejection");
            return {rejection};
        }
    }
    if (test.rejection) throw std::runtime_error(test.name + " was not rejected");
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
