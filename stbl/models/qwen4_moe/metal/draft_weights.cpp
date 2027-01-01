#include "models/qwen4_moe/metal/draft_weights.h"

#include <string.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/host_jobs.h"
#include "models/qwen4_moe/metal/route_select.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kChunk = 512;              // rows a thread packs at a time
constexpr uint32_t kGroupThreads = 4 * 32;    // four SIMD groups

bool refuse(ComputeError &err, const char *field, const std::string &why) {
    err = {field, why};
    return false;
}

// bf16_to_f32 of reference.h, inline so that the loops below vectorize.
float widen(uint16_t word) {
    const uint32_t bits = uint32_t{word} << 16;
    float v;
    memcpy(&v, &bits, sizeof v);
    return v;
}

bool draft_shape(uint64_t rows, uint32_t k) { return rows && rows % kDraftRows == 0 && rows <= UINT32_MAX && k && k % 512 == 0; }

// Threadgroups for `rows` rows. The kernels skip the SIMD groups after the last row.
KernelGrid row_grid(uint32_t rows) {
    constexpr uint32_t per_group = kGroupThreads / 32 * kDraftRows;
    return {(rows + per_group - 1) / per_group, kGroupThreads};
}

}  // namespace

bool read_draft_expert(const stbl::metal::weights::WeightStore &store, uint32_t expert, ExpertWords &out, std::string &error) {
    namespace weights = stbl::metal::weights;
    weights::ExpertDescriptor e;
    weights::Error err;
    bool ok = store.locate_expert(weights::ExpertGroup::kMtp, 0, expert, e, err);
    if (ok && e.projections.size() != 2) return error = "expected two matrices", false;
    std::vector<uint16_t> *const words[] = {&out.gate_up, &out.down};
    std::vector<uint8_t> packed, exceptions;
    for (size_t i = 0; ok && i < 2; ++i) {
        const auto &p = e.projections[i];
        packed.resize(p.packed_bytes), exceptions.resize(p.exception_range.length);
        words[i]->resize(static_cast<size_t>(p.rows) * p.k);
        ok = store.read_into(p.packed_range, packed.data(), packed.size(), err) &&
             store.read_into(p.exception_range, exceptions.data(), exceptions.size(), err) &&
             weights::WeightStore::decode_expert_projection_into(p, packed.data(), packed.size(), exceptions.data(), exceptions.size(),
                                                                 words[i]->data(), words[i]->size(), true, err);
    }
    if (!ok) error = err.format();
    return ok;
}

bool pack_draft_row(const uint16_t *words, uint32_t k, uint8_t *out) {
    memset(out, 0, k / 2);
    for (uint32_t first = 0; first < k; first += kDraftGroup) {
        float w[kDraftGroup];
        bool finite = true;
        for (uint32_t i = 0; i < kDraftGroup; ++i) {
            finite &= (words[first + i] & 0x7f80u) != 0x7f80u;
            w[i] = widen(words[first + i]);
        }
        if (!finite) return false;
        float low = 0, high = 0;
        for (float v : w) low = std::min(low, v), high = std::max(high, v);
        float scale = (-low > high ? low : high) / -8.0f;
        if (std::fabs(scale) < FLT_MIN) scale = 0;  // its inverse would overflow
        const float inverse = scale != 0 ? 1.0f / scale : 0.0f;
        for (uint32_t i = 0; i < kDraftGroup; ++i) {
            // w / scale is -8 to 8, so the sum is positive and the cast rounds to the nearest code.
            const int code = std::min(15, static_cast<int>(w[i] * inverse + 8.5f));
            out[(first + i) / 16 * 8 + i % 8] |= static_cast<uint8_t>(i % 16 < 8 ? code : code << 4);
        }
        const uint16_t stored = f32_to_bf16_rne(scale);
        memcpy(out + k / 2 + first / kDraftGroup * 2, &stored, 2);
    }
    return true;
}

uint32_t draft_candidates(const uint16_t *logits, uint32_t rows, uint32_t (&out)[kDraftCandidates]) {
    // Flipping the 15 low bits of negative words orders all of them as integers, which a compiler can
    // scan many at a time. Infinities and NaNs end up at both ends.
    const auto key = [](uint16_t word) {
        const auto v = static_cast<int16_t>(word);
        return static_cast<int16_t>(v ^ (v < 0 ? 0x7fff : 0));
    };
    constexpr int16_t kInf = 0x7f80, kMinusInf = -0x7f81;
    constexpr uint32_t kBlock = 256;
    int16_t best[kDraftCandidates];
    uint32_t n = 0;
    for (uint32_t first = 0; first < rows; first += kBlock) {
        const uint32_t end = std::min(rows, first + kBlock);
        int16_t low = INT16_MAX, high = INT16_MIN;
        for (uint32_t i = first; i < end; ++i) {
            const int16_t v = key(logits[i]);
            low = std::min(low, v), high = std::max(high, v);
        }
        if (high >= kInf || low <= kMinusInf) return 0;
        if (n == kDraftCandidates && high <= best[n - 1]) continue;
        for (uint32_t i = first; i < end; ++i) {
            const int16_t v = key(logits[i]);
            if (n == kDraftCandidates && v <= best[n - 1]) continue;
            uint32_t at = n < kDraftCandidates ? n++ : n - 1;
            for (; at && v > best[at - 1]; --at) best[at] = best[at - 1], out[at] = out[at - 1];
            best[at] = v, out[at] = i;
        }
    }
    std::sort(out, out + n);
    return n;
}

bool DraftWeights::pack_head(const Dispatcher &d, const ModelShape &s, const ExactRow &row, ComputeError &err) {
    if (d.library_sha256(kDraftLibrary).empty()) return refuse(err, "draft_head", "the 4-bit kernels are not loaded");
    if (!draft_shape(s.vocab, s.hidden)) return refuse(err, "draft_head", "no 4-bit layout for this output head");
    const uint64_t pitch = draft_row_bytes(s.hidden);
    DeviceBuffer buffer;
    if (!d.alloc_shared(head_bytes(s), buffer, err)) return false;
    auto *dst = static_cast<uint8_t *>(buffer.contents());
    const bool packed = run_jobs((s.vocab + kChunk - 1) / kChunk, [&](uint32_t chunk) {
        std::vector<uint16_t> words(s.hidden);
        for (uint32_t r = chunk * kChunk; r < std::min(s.vocab, (chunk + 1) * kChunk); ++r) {
            row(r, words.data());
            if (!pack_draft_row(words.data(), s.hidden, dst + r * pitch)) return false;
        }
        return true;
    });
    if (!packed) return refuse(err, "draft_head", "the output head has a value that is not finite");
    vocab_ = s.vocab, hidden_ = s.hidden;
    head_ = std::move(buffer);
    return true;
}

bool DraftWeights::pack_experts(const Dispatcher &d, const ModelShape &s, const ReadExpert &read, ComputeError &err) {
    if (d.library_sha256(kDraftLibrary).empty()) return refuse(err, "draft_experts", "the 4-bit kernels are not loaded");
    const uint64_t stride = expert_bytes(s);
    // The kernels find an expert's rows with 32 bits. One threadgroup chooses the routes, a thread for each expert.
    if (!draft_shape(2 * uint64_t{s.inter}, s.hidden) || !draft_shape(s.hidden, s.inter) || !s.experts || s.experts % 32 ||
        s.experts > std::min(kMaxRouterExperts, d.device_caps().max_total_threads_per_threadgroup) || !s.top_k ||
        s.top_k > kMaxRoutedExperts || stride > UINT32_MAX)
        return refuse(err, "draft_experts", "no 4-bit layout for these experts");
    DeviceBuffer buffer, routes;
    if (!d.alloc_shared(s.experts * stride, buffer, err) || !d.alloc_shared(sizeof(DraftRoutes), routes, err)) return false;
    memset(routes.contents(), 0, sizeof(DraftRoutes));
    auto *dst = static_cast<uint8_t *>(buffer.contents());
    std::mutex mu;
    std::string first;  // the failure that ended the work
    const bool packed = run_jobs(s.experts, [&](uint32_t expert) {
        std::string why;
        try {
            ExpertWords words;
            const auto pack = [&](const std::vector<uint16_t> &w, uint32_t rows, uint32_t k, uint8_t *out) {
                if (w.size() != uint64_t{rows} * k) return why = "a matrix of another shape", false;
                for (uint32_t r = 0; r < rows; ++r)
                    if (!pack_draft_row(w.data() + uint64_t{r} * k, k, out + r * draft_row_bytes(k)))
                        return why = "a value that is not finite", false;
                return true;
            };
            uint8_t *out = dst + expert * stride;
            if (read(expert, words, why) && pack(words.gate_up, 2 * s.inter, s.hidden, out) &&
                pack(words.down, s.hidden, s.inter, out + 2 * s.inter * draft_row_bytes(s.hidden))) return true;
        } catch (const std::exception &e) {
            why = e.what();
        }
        std::lock_guard<std::mutex> lock(mu);
        if (first.empty()) first = "expert " + std::to_string(expert) + ": " + why;
        return false;
    });
    if (!packed) return refuse(err, "draft_experts", first);
    shape_ = s;
    experts_ = std::move(buffer), routes_ = std::move(routes);
    return true;
}

bool DraftWeights::encode_routes(const Dispatcher &d, CommandBatch &batch, const DeviceSpan &logits, ComputeError &err) const {
    if (!experts_.valid()) return refuse(err, "draft_experts", "no experts");
    const uint64_t bytes = uint64_t{shape_.top_k} * 4;
    const KernelBuffer args[] = {
        kernel_arg(logits, uint64_t{shape_.experts} * 2, false),
        kernel_arg({&routes_, offsetof(DraftRoutes, ids)}, bytes, true),
        kernel_arg({&routes_, offsetof(DraftRoutes, weights)}, bytes, true),
    };
    const uint32_t params[] = {shape_.experts, shape_.top_k};
    return d.encode_kernel(batch, kDraftLibrary, "qw_draft_routes", args, 3, params, sizeof params, {1, shape_.experts}, err);
}

bool DraftWeights::encode_experts(const Dispatcher &d, CommandBatch &batch, const DeviceSpan &input, const DeviceSpan &scratch,
                                  const RoutedScratchLayout &layout, const DeviceSpan &output, ComputeError &err) const {
    const auto &s = shape_;
    if (!experts_.valid()) return refuse(err, "draft_experts", "no experts");
    const uint64_t gate_up_rows = 2 * uint64_t{s.inter}, hidden = s.hidden, top_k = s.top_k;
    const auto at = [&](uint64_t offset) { return DeviceSpan{scratch.buffer, scratch.offset_bytes + offset}; };
    const DeviceSpan gate_up = at(layout.gate_up_bf16), mid = at(layout.mid_bf16), down = at(layout.down_bf16);
    // One dispatch for all ranks. x_step words lie between their inputs, 0 if they share one.
    const auto project = [&](uint32_t rows, uint32_t k, uint64_t first, const DeviceSpan &x, uint64_t x_step,
                             const DeviceSpan &y, uint64_t y_step) {
        const KernelBuffer args[] = {
            kernel_arg({&experts_, 0}, experts_.bytes(), false),
            kernel_arg({&routes_, offsetof(DraftRoutes, ids)}, top_k * 4, false),
            kernel_arg(x, (x_step * (top_k - 1) + k) * 2, false),
            kernel_arg(y, (y_step * (top_k - 1) + rows) * 2, true),
        };
        const uint32_t params[] = {rows, k, s.top_k, s.experts, static_cast<uint32_t>(first), static_cast<uint32_t>(expert_bytes(s)),
                                   static_cast<uint32_t>(x_step), static_cast<uint32_t>(y_step)};
        return d.encode_kernel(batch, kDraftLibrary, "qw_draft_experts", args, 4, params, sizeof params, row_grid(rows * s.top_k), err);
    };
    SwiGluView act;
    act.inter = static_cast<int32_t>(s.inter), act.count = s.top_k;
    act.gate_up_stride_elems = layout.gate_up_bf16_stride / 2, act.mid_stride_elems = layout.mid_bf16_stride / 2;
    act.gate_up_bf16 = scratch.buffer->slice(gate_up.offset_bytes, top_k * layout.gate_up_bf16_stride);
    act.mid_bf16 = scratch.buffer->slice(mid.offset_bytes, top_k * layout.mid_bf16_stride);
    const KernelBuffer sum[] = {
        kernel_arg(down, top_k * layout.down_bf16_stride, false),
        kernel_arg({&routes_, offsetof(DraftRoutes, weights)}, top_k * 4, false),
        kernel_arg(output, hidden * 2, true),
    };
    const uint32_t sum_params[] = {s.hidden, s.top_k, static_cast<uint32_t>(layout.down_bf16_stride / 2)};
    return project(static_cast<uint32_t>(gate_up_rows), s.hidden, 0, input, 0, gate_up, layout.gate_up_bf16_stride / 2) &&
           d.encode_swiglu(batch, act, {scratch.buffer, scratch.buffer, nullptr, nullptr}, err) &&
           project(s.hidden, s.inter, gate_up_rows * draft_row_bytes(s.hidden), mid, layout.mid_bf16_stride / 2,
                   down, layout.down_bf16_stride / 2) &&
           d.encode_kernel(batch, kDraftLibrary, "qw_draft_sum", sum, 3, sum_params, sizeof sum_params, {(s.hidden + 255) / 256, 256}, err);
}

bool DraftWeights::encode_head(const Dispatcher &d, CommandBatch &batch, uint32_t rows, const DeviceSpan &input,
                               const DeviceSpan &output, ComputeError &err) const {
    if (!head_.valid() || rows > vocab_ || !draft_shape(rows, hidden_)) return refuse(err, "draft_head", "invalid projection");
    const KernelBuffer args[] = {
        kernel_arg({&head_, 0}, rows * draft_row_bytes(hidden_), false),
        kernel_arg(input, uint64_t{hidden_} * 2, false),
        kernel_arg(output, uint64_t{rows} * 2, true),
    };
    const uint32_t params[] = {rows, hidden_};
    return d.encode_kernel(batch, kDraftLibrary, "qw_draft_head", args, 3, params, sizeof params, row_grid(rows), err);
}

}  // namespace stbl::models::qwen4_moe::metal
