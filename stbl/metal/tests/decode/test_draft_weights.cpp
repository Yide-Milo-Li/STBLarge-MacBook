// The 4-bit copies that drafts use: the format against its error bound, the kernels against a host
// reference written from the format's description, and the exact rows that score the candidates.
//
// test_draft_weights KERNELS    (stbl/metal/compute/kernels.metal, the other sources are found from it)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/draft_weights.h"
#include "models/qwen4_moe/metal/packed_head.h"
#include "models/qwen4_moe/metal/reference/mtp.h"
#include "models/qwen4_moe/metal/route_select.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

void ok(bool done, const ComputeError &err, const std::string &what) { require(done, what + ": " + err.format()); }

using Words = std::vector<uint16_t>;
std::mt19937 rng(7);

Words normal_words(size_t n, float deviation) {
    std::normal_distribution<float> d(0, deviation);
    Words w(n);
    for (auto &v : w) v = f32_to_bf16_rne(d(rng));
    return w;
}

// Value c of a packed row of k values.
double unpack(const uint8_t *row, uint32_t k, uint32_t c) {
    const uint8_t byte = row[c / 16 * 8 + c % 8];
    const int code = c % 16 < 8 ? byte & 15 : byte >> 4;
    uint16_t scale;
    memcpy(&scale, row + k / 2 + c / 32 * 2, 2);
    return double{bf16_to_f32(scale)} * (code - 8);
}

void check_row(const Words &w, const std::string &what) {
    const auto k = static_cast<uint32_t>(w.size());
    std::vector<uint8_t> row(draft_row_bytes(k) + 1, 0xee);
    require(pack_draft_row(w.data(), k, row.data()) && row.back() == 0xee, what + ": not packed, or past the end");
    for (uint32_t g = 0; g < k; g += kDraftGroup) {
        double most = 0;
        for (uint32_t i = g; i < g + kDraftGroup; ++i) most = std::max(most, std::fabs(double{bf16_to_f32(w[i])}));
        uint16_t stored;
        memcpy(&stored, row.data() + k / 2 + g / 32 * 2, 2);
        const double scale = bf16_to_f32(stored), step = std::fabs(scale);
        // Below the smallest normal number the whole group becomes zero.
        require(step == most / 8 || (!step && most / 8 < 0x1p-126), what + ": the scale is not an eighth of the largest value");
        for (uint32_t i = g; i < g + kDraftGroup; ++i) {
            const double v = bf16_to_f32(w[i]), off = std::fabs(unpack(row.data(), k, i) - v);
            const bool clipped = step && v / scale > 7.5;
            require(off <= (step ? step * (clipped ? 1 : 0.5) * (1 + 1e-5) : most), what + ": value " + std::to_string(i) + " is too far off");
            if (std::fabs(v) == most && step && v / scale < 0) require(off == 0, what + ": the largest value is not exact");
        }
    }
}

void check_format() {
    for (uint32_t k : {512u, 1024u, 2048u})
        for (float deviation : {1e-30f, 1e-3f, 0.02f, 1.0f, 1e30f}) check_row(normal_words(k, deviation), "normal values");
    check_row(Words(512, 0), "zeros");
    check_row(Words(512, 0x8000), "negative zeros");
    check_row(Words(512, 0x0001), "the smallest subnormal");
    check_row(Words(512, 0x7f7f), "the largest value");
    Words both(512);
    for (size_t i = 0; i < both.size(); ++i) both[i] = i % 2 ? 0x3f80 : 0xbf80;
    check_row(both, "one of each sign");
    Words any(2048);
    for (auto &w : any) do w = static_cast<uint16_t>(rng()); while ((w & 0x7f80) == 0x7f80);
    check_row(any, "random bits");
    std::vector<uint8_t> row(draft_row_bytes(512));
    for (uint16_t bad : {0x7f80, 0xff80, 0x7fc0, 0xffff}) {
        Words w(512, 0x3f80);
        w[511] = bad;
        require(!pack_draft_row(w.data(), 512, row.data()), "a value that is not finite was packed");
    }
    std::cout << "PASS 4-bit rows within half a scale of every value\n";
}

// y = W x for `rows` packed rows, and what FP32 sums and the BF16 output may be off by.
void check_product(const uint8_t *packed, uint32_t rows, uint32_t k, const uint16_t *x, const uint16_t *y, const std::string &what) {
    const uint64_t pitch = draft_row_bytes(k);
    for (uint32_t r = 0; r < rows; ++r) {
        double sum = 0, size = 0;
        for (uint32_t c = 0; c < k; ++c) {
            const double input = bf16_to_f32(x[c]), term = unpack(packed + r * pitch, k, c) * input;
            uint16_t scale;
            memcpy(&scale, packed + r * pitch + k / 2 + c / 32 * 2, 2);
            sum += term, size += std::fabs(8 * bf16_to_f32(scale) * input);
        }
        const double off = std::fabs(bf16_to_f32(y[r]) - sum);
        require(off <= std::fabs(sum) * 0x1p-8 + size * 0x1p-20, what + ": row " + std::to_string(r) + " is off by " + std::to_string(off));
    }
}

DeviceBuffer shared(const Dispatcher &d, const Words &words) {
    DeviceBuffer b;
    ComputeError err;
    ok(d.alloc_shared(words.size() * 2, b, err), err, "a buffer");
    memcpy(b.contents(), words.data(), words.size() * 2);
    return b;
}

void run(const Dispatcher &d, const std::function<bool(CommandBatch &, ComputeError &)> &encode, const std::string &what) {
    CommandBatch batch;
    ComputeError err;
    GemvTiming timing;
    ok(d.begin_batch(batch, err) && encode(batch, err) && d.commit(batch, err) && d.wait(batch, timing, err), err, what);
}

void check_head(const Dispatcher &d) {
    const std::pair<uint32_t, uint32_t> shapes[] = {{8, 512}, {40, 512}, {128, 2048}, {1032, 1024}, {4096, 2048}};
    for (const auto &shape : shapes) {
        const uint32_t rows = shape.first, k = shape.second;
        const std::string what = "a head of " + std::to_string(rows) + " x " + std::to_string(k);
        ModelShape s;
        s.vocab = rows, s.hidden = k;
        const Words w = normal_words(size_t{rows} * k, 0.02f), x = normal_words(k, 1.5f);
        DraftWeights head;
        ComputeError err;
        ok(head.pack_head(d, s, [&](uint32_t r, uint16_t *out) { std::copy_n(w.data() + size_t{r} * k, k, out); }, err), err, what);
        require(head.bytes() == DraftWeights::head_bytes(s), what + ": other bytes than promised");
        std::vector<uint8_t> packed(rows * draft_row_bytes(k));
        for (uint32_t r = 0; r < rows; ++r) pack_draft_row(w.data() + size_t{r} * k, k, packed.data() + r * draft_row_bytes(k));
        const auto input = shared(d, x);
        for (uint32_t prefix : {rows, rows / 16 * 8}) {
            if (!prefix) continue;
            const auto output = shared(d, Words(rows + 1, 0x1234));
            run(d, [&](CommandBatch &b, ComputeError &e) { return head.encode_head(d, b, prefix, {&input, 0}, {&output, 0}, e); }, what);
            const auto *y = static_cast<const uint16_t *>(output.contents());
            check_product(packed.data(), prefix, k, x.data(), y, what);
            require(std::all_of(y + prefix, y + rows + 1, [](uint16_t v) { return v == 0x1234; }), what + ": wrote past its rows");
        }
        for (uint32_t bad : {0u, 4u, rows + 8}) {
            CommandBatch batch;
            const auto output = shared(d, Words(rows + 8));
            require(d.begin_batch(batch, err) && !head.encode_head(d, batch, bad, {&input, 0}, {&output, 0}, err) && err.field == "draft_head",
                    what + ": took " + std::to_string(bad) + " rows");
        }
    }
    ModelShape s;
    DraftWeights head;
    ComputeError err;
    const auto one = [](uint32_t, uint16_t *out) { std::fill_n(out, 512, 0x3f80); };
    for (auto [rows, k] : {std::pair{12u, 512u}, {8u, 544u}}) {
        s.vocab = rows, s.hidden = k;
        require(!head.pack_head(d, s, one, err) && !head.bytes(), "took a shape without a layout");
    }
    s.vocab = 1024, s.hidden = 512;
    require(!head.pack_head(d, s, [&](uint32_t r, uint16_t *out) { one(r, out); if (r == 777) out[3] = 0x7fc0; }, err) && !head.bytes(),
            "packed a head with a NaN");
    std::cout << "PASS 4-bit head against the host at five shapes, prefixes and refusals\n";
}

// Each step of the routed experts from what the step before it left.
void check_experts(const Dispatcher &d) {
    for (uint32_t hidden : {512u, 1024u, 2048u}) for (uint32_t top_k : {1u, 4u, 8u}) {
        const std::string what = std::to_string(top_k) + " experts of " + std::to_string(hidden);
        ModelShape s;
        s.hidden = hidden, s.inter = 512, s.experts = 32, s.top_k = top_k;
        const uint32_t k = s.hidden, inter = s.inter;
        std::vector<ExpertWords> exact(s.experts);
        for (auto &e : exact) e = {normal_words(size_t{2} * inter * k, 0.02f), normal_words(size_t{k} * inter, 0.05f)};
        DraftWeights draft;
        ComputeError err;
        std::atomic<int> reads{0};
        ok(draft.pack_experts(d, s, [&](uint32_t e, ExpertWords &w, std::string &) { return ++reads, w = exact[e], true; }, err), err, what);
        require(reads == int(s.experts) && draft.bytes() == s.experts * DraftWeights::expert_bytes(s) + sizeof(DraftRoutes), what + ": other bytes or reads");
        auto &routes = *static_cast<DraftRoutes *>(draft.routes().contents());
        for (uint32_t t = 0; t < top_k; ++t) routes.ids[t] = (5 + 7 * t) % s.experts, routes.weights[t] = 1.0f / (t + 2);
        RoutedScratchLayout layout;
        ok(routed_scratch_layout({int32_t(k), int32_t(inter), s.experts, top_k}, kRoutedTraceNone, layout, err), err, what);
        const Words x = normal_words(k, 1.5f);
        const auto input = shared(d, x), scratch = shared(d, Words(layout.total_bytes / 2 + 9, 0x1234)), output = shared(d, Words(k + 1, 0x1234));
        run(d, [&](CommandBatch &b, ComputeError &e) { return draft.encode_experts(d, b, {&input, 0}, {&scratch, 16}, layout, {&output, 0}, e); }, what);
        const auto *steps = static_cast<const uint16_t *>(scratch.contents()) + 8, *out = static_cast<const uint16_t *>(output.contents());
        std::vector<double> sum(k), size(k);
        for (uint32_t t = 0; t < top_k; ++t) {
            const auto &e = exact[routes.ids[t]];
            const auto *gate_up = steps + (layout.gate_up_bf16 + t * layout.gate_up_bf16_stride) / 2;
            const auto *mid = steps + (layout.mid_bf16 + t * layout.mid_bf16_stride) / 2, *down = steps + (layout.down_bf16 + t * layout.down_bf16_stride) / 2;
            const auto product = [&](const Words &w, uint32_t rows, uint32_t n, const uint16_t *in, const uint16_t *y, const char *step) {
                std::vector<uint8_t> packed(rows * draft_row_bytes(n));
                for (uint32_t r = 0; r < rows; ++r) pack_draft_row(w.data() + size_t{r} * n, n, packed.data() + r * draft_row_bytes(n));
                check_product(packed.data(), rows, n, in, y, what + ", rank " + std::to_string(t) + step);
            };
            product(e.gate_up, 2 * inter, k, x.data(), gate_up, " gate/up");
            Words want(inter);
            std::vector<float> f32(inter), silu(inter);
            swiglu_bf16_ref(gate_up, int32_t(inter), want.data(), f32.data(), silu.data());
            for (uint32_t i = 0; i < inter; ++i)
                require(std::fabs(bf16_to_f32(mid[i]) - bf16_to_f32(want[i])) <= std::fabs(bf16_to_f32(want[i])) * 0x1p-7, what + ": SwiGLU");
            product(e.down, k, inter, mid, down, " down");
            for (uint32_t i = 0; i < k; ++i) {
                const double term = double{routes.weights[t]} * bf16_to_f32(down[i]);
                sum[i] += term, size[i] += std::fabs(term);
            }
        }
        for (uint32_t i = 0; i < k; ++i)
            require(std::fabs(bf16_to_f32(out[i]) - sum[i]) <= std::fabs(sum[i]) * 0x1p-8 + size[i] * 0x1p-20, what + ": weighted sum");
        require(out[k] == 0x1234 && steps[layout.total_bytes / 2] == 0x1234 && steps[-1] == 0x1234,
                what + ": wrote outside its vectors");

        // An id that no expert has reads the last one instead of other memory.
        if (top_k != 1) continue;
        routes.ids[0] = 0xffffffffu;
        const auto stray = shared(d, Words(k)), last = shared(d, Words(k));
        for (auto *y : {&stray, &last}) {
            run(d, [&](CommandBatch &b, ComputeError &e) { return draft.encode_experts(d, b, {&input, 0}, {&scratch, 16}, layout, {y, 0}, e); }, what);
            routes.ids[0] = s.experts - 1;
        }
        require(!memcmp(stray.contents(), last.contents(), k * 2), what + ": a stray id");
    }
    std::cout << "PASS 4-bit experts step by step against the host\n";
}

// The routes of the kernel against those of select_routes, with and without equal logits.
void check_routes(const Dispatcher &d) {
    const ExpertWords zero{Words(size_t{1024} * 512), Words(size_t{512} * 512)};
    for (uint32_t experts : {32u, 256u}) for (uint32_t top_k : {1u, 4u, 8u}) {
        ModelShape s;
        s.hidden = 512, s.inter = 512, s.experts = experts, s.top_k = top_k;
        DraftWeights draft;
        ComputeError err;
        ok(draft.pack_experts(d, s, [&](uint32_t, ExpertWords &w, std::string &) { return w = zero, true; }, err), err, "experts");
        const auto &got = *static_cast<const DraftRoutes *>(draft.routes().contents());
        for (int kind = 0; kind < 8; ++kind) {
            Words logits = normal_words(experts, kind % 4 == 3 ? 40.0f : 3.0f);
            if (kind % 4 == 1) for (auto &v : logits) v &= 0xffc0;  // many equal ones
            if (kind % 4 == 2) std::fill(logits.begin(), logits.end(), uint16_t(kind == 2 ? 0x3f80 : 0xbf80));
            const auto input = shared(d, logits);
            run(d, [&](CommandBatch &b, ComputeError &e) { return draft.encode_routes(d, b, {&input, 0}, e); }, "routes");
            RouteSelection want;
            ok(select_routes(logits.data(), {512, 512, experts, top_k}, want, nullptr, err), err, "host routes");
            // Torch's order among equal scores is its own, the members and their weights are the same.
            std::vector<std::pair<uint32_t, float>> a, b;
            for (uint32_t t = 0; t < top_k; ++t) {
                a.push_back({got.ids[t], got.weights[t]}), b.push_back({want.expert_ids[t], want.weights[t]});
                require(bf16_to_f32(logits[got.ids[t]]) == bf16_to_f32(logits[want.expert_ids[t]]), "a route of another rank");
            }
            std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
            for (uint32_t t = 0; t < top_k; ++t)
                require(a[t].first == b[t].first && std::fabs(a[t].second - b[t].second) <= 1e-6f * b[t].second + 1e-30f, "other routes or weights");
        }
    }
    std::cout << "PASS routes of a draft against the host selection\n";
}

// Whatever goes wrong with one expert ends the work, names it and leaves nothing behind.
void check_failed_experts(const Dispatcher &d) {
    ModelShape s;
    s.hidden = 512, s.inter = 512, s.experts = 32, s.top_k = 4;
    const ExpertWords good{Words(size_t{1024} * 512, 0x3f80), Words(size_t{512} * 512, 0x3f80)};
    const std::pair<const char *, std::function<bool(ExpertWords &, std::string &)>> faults[] = {
        {"injected", [](ExpertWords &, std::string &why) { return why = "injected", false; }},
        {"thrown", [](ExpertWords &, std::string &) -> bool { throw std::runtime_error("thrown"); }},
        {"not finite", [](ExpertWords &w, std::string &) { return w.down[9] = 0x7f80, true; }},
        {"another shape", [](ExpertWords &w, std::string &) { return w.gate_up.pop_back(), true; }},
    };
    for (const auto &[reason, fault] : faults) {
        DraftWeights draft;
        ComputeError err;
        std::atomic<int> running{0}, most{0};
        const auto read = [&, &fault = fault](uint32_t e, ExpertWords &w, std::string &why) {
            struct Scope { std::atomic<int> &n; ~Scope() { --n; } } scope{running};
            most = std::max(most.load(), ++running);
            w = good;
            return e != 21 || fault(w, why);
        };
        require(!draft.pack_experts(d, s, read, err) && err.message.rfind("expert 21: ", 0) == 0 &&
                    err.message.find(reason) != std::string::npos, std::string("a fault was missed: ") + reason + ", " + err.format());
        require(!running && most <= 8 && !draft.bytes(), "a failed build left readers or memory");
        CommandBatch batch;
        const auto x = shared(d, Words(8192));
        require(d.begin_batch(batch, err) && !draft.encode_experts(d, batch, {&x, 0}, {&x, 1024}, {}, {&x, 2048}, err), "experts after a failed build");
        ok(draft.pack_experts(d, s, [&](uint32_t, ExpertWords &w, std::string &) { return w = good, true; }, err), err, "a second build");
    }
    std::cout << "PASS failed reads of draft experts\n";
}

void check_candidates() {
    for (uint32_t rows : {1u, 2u, 7u, 8u, 9u, 255u, 256u, 257u, 4096u, 5000u}) {
        for (int kind = 0; kind < 5; ++kind) {
            Words w = normal_words(rows, kind == 1 ? 1e-3f : 5);
            if (kind == 2) for (auto &v : w) v &= 0xfff0;              // many ties
            if (kind == 3) for (auto &v : w) v |= 0x8000;              // all negative
            if (kind == 4) for (auto &v : w) v = rng() % 2 ? 0 : 0x8000;  // zeros of both signs
            uint32_t ids[kDraftCandidates];
            const uint32_t n = draft_candidates(w.data(), rows, ids);
            std::vector<uint32_t> want(rows);
            for (uint32_t i = 0; i < rows; ++i) want[i] = i;
            const auto before = [&](uint32_t a, uint32_t b) {
                const float x = bf16_to_f32(w[a]), y = bf16_to_f32(w[b]);
                return x != y ? x > y : std::signbit(x) != std::signbit(y) ? std::signbit(y) : a < b;
            };
            std::stable_sort(want.begin(), want.end(), before);
            want.resize(std::min(rows, kDraftCandidates));
            std::sort(want.begin(), want.end());
            require(n == want.size() && std::equal(want.begin(), want.end(), ids), "wrong candidates of " + std::to_string(rows) + " rows, kind " + std::to_string(kind));
            for (uint16_t bad : {0x7f80, 0xff80, 0x7fff, 0xffc0}) {
                Words broken = w;
                broken[rng() % rows] = bad;
                require(!draft_candidates(broken.data(), rows, ids), "took a logit that is not finite");
            }
        }
    }
    std::cout << "PASS candidates of the 4-bit logits\n";
}

// The F11 rows give back the words, and the candidates hold the first two tokens of the exact head.
void check_exact(const Dispatcher &d) {
    constexpr uint32_t rows = 4096, k = 2048, inputs = 12;
    Words w = normal_words(size_t{rows} * k, 0.02f);
    for (size_t i = 0; i < w.size(); i += 37) w[i] = static_cast<uint16_t>(rng()) & 0xbfff;  // exponents outside a row's window
    std::shared_ptr<const PackedHead> f11;
    ComputeError err;
    ok(PackedHead::pack(d, w.data(), rows, k, 1536, f11, err), err, "the F11 head");
    Words got(k);
    for (uint32_t r = 0; r < rows; ++r) {
        f11->row(r, got.data());
        require(std::equal(got.begin(), got.end(), w.data() + size_t{r} * k), "F11 row " + std::to_string(r) + " differs");
    }
    ModelShape s;
    s.vocab = rows, s.hidden = k;
    DraftWeights head;
    ok(head.pack_head(d, s, [&](uint32_t r, uint16_t *out) { f11->row(r, out); }, err), err, "the 4-bit head");
    for (uint32_t n = 0; n < inputs; ++n) {
        // An input near the sum of two rows, as a language model's are near the rows of likely tokens.
        Words x = normal_words(k, 1);
        const uint32_t a = rng() % rows, b = rng() % rows;
        for (uint32_t i = 0; i < k; ++i)
            x[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) + 10 * (bf16_to_f32(w[size_t{a} * k + i]) + bf16_to_f32(w[size_t{b} * k + i])));
        const auto input = shared(d, x), output = shared(d, Words(rows));
        run(d, [&](CommandBatch &batch, ComputeError &e) { return head.encode_head(d, batch, rows, {&input, 0}, {&output, 0}, e); }, "the head");
        Words exact(rows);
        gemv_bf16_ref(w.data(), rows, k, x.data(), nullptr, exact.data());
        const auto want = reference::draft_top_two(exact);
        uint32_t ids[kDraftCandidates];
        require(draft_candidates(static_cast<const uint16_t *>(output.contents()), rows, ids) == kDraftCandidates, "no candidates");
        for (int32_t token : {want.token, want.alternate})
            require(std::find(ids, ids + kDraftCandidates, static_cast<uint32_t>(token)) != ids + kDraftCandidates,
                    "token " + std::to_string(token) + " is no candidate");
    }
    std::cout << "PASS F11 rows and the first two tokens among the candidates\n";
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 2, "usage: test_draft_weights stbl/metal/compute/kernels.metal");
    const std::string kernels = argv[1], dir = kernels.substr(0, kernels.find_last_of('/') + 1);
    std::unique_ptr<Dispatcher> d;
    ComputeError err;
    ok(Dispatcher::create(kernels, "", d, err) &&
           d->load_library(Dispatcher::kF11ColumnsLibrary, dir + "kernels_f11_columns.metal", err) &&
           d->load_library(kDraftLibrary, dir + "../../models/qwen4_moe/metal/kernels_qwen4_draft.metal", err), err, "the kernels");
    check_format();
    check_head(*d);
    check_experts(*d);
    check_routes(*d);
    check_failed_experts(*d);
    check_candidates();
    check_exact(*d);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
