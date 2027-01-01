#include "models/qwen4_moe/metal/packed_head.h"

#include <string.h>

#include <algorithm>
#include <string>

#include "core/f11_format.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/host_jobs.h"
#include "models/qwen4_moe/metal/reference/mtp.h"

namespace stbl::models::qwen4_moe::metal {

using namespace stbl::metal::compute;

namespace {

constexpr uint32_t kChunk = 512;  // rows a thread encodes at a time
constexpr uint64_t kPage = 4096;

bool refuse(ComputeError &err, const char *why) {
    err = {"head", why};
    return false;
}

uint64_t align(uint64_t n, uint64_t to) { return (n + to - 1) / to * to; }

}  // namespace

bool PackedHead::pack(const Dispatcher &d, const uint16_t *words, uint32_t rows, uint32_t k, uint32_t step,
                      std::shared_ptr<const PackedHead> &out, ComputeError &err) {
    if (!words || !rows || !step || rows % 4 || step % 4 || !k || k % f11::kSegVals || rows > INT32_MAX || k > INT32_MAX)
        return refuse(err, "no F11 layout for this matrix");
    if (d.library_sha256(Dispatcher::kF11ColumnsLibrary).empty()) return refuse(err, "the grouped F11 kernels are not loaded");
    auto head = std::make_shared<PackedHead>();
    head->rows_ = rows, head->k_ = k;

    struct Chunk {
        uint32_t block, first, rows;  // first row within the block
        uint64_t exceptions = 0, before = 0;
        uint16_t maximum = 0;
    };
    std::vector<Chunk> chunks;
    for (uint32_t first = 0; first < rows; first += std::min(step, rows - first)) {
        const uint32_t n = std::min(step, rows - first);
        for (uint32_t r = 0; r < n; r += kChunk) chunks.push_back({uint32_t(head->blocks_.size()), r, std::min(kChunk, n - r)});
        head->blocks_.push_back({first, n});
    }
    // Count the exceptions first. They decide where each block starts.
    const auto source = [&](const Chunk &c) { return words + uint64_t{head->blocks_[c.block].first + c.first} * k; };
    run_jobs(uint32_t(chunks.size()), [&](uint32_t i) {
        Chunk &c = chunks[i];
        for (uint32_t r = 0; r < c.rows; ++r) {
            const uint16_t *w = source(c) + uint64_t{r} * k;
            const uint32_t base = f11::row_base(w, int(k));
            for (uint32_t j = 0; j < k; ++j) {
                c.maximum = std::max<uint16_t>(c.maximum, w[j] & 0x7fffu);
                c.exceptions += ((w[j] >> 7) & 0xffu) - base > 6u;
            }
        }
        return true;
    });
    for (Chunk &c : chunks) {
        Block &b = head->blocks_[c.block];
        c.before = b.exception_bytes;
        b.exception_bytes += c.exceptions;
        head->maximum_ = std::max(head->maximum_, c.maximum);
    }
    uint64_t at = 0;
    for (Block &b : head->blocks_) {
        b.weights = at;
        b.exceptions = at + f11::expert_block_bytes(int(b.rows), int(k));
        at = align(b.exceptions + b.exception_bytes + f11_k_records_overrun_bytes(int32_t(k)), kPage);
    }
    if (!d.alloc_shared(at, head->buffer_, err)) return false;
    auto *base = static_cast<uint8_t *>(head->buffer_.contents());
    const uint64_t pitch = f11::row_bytes_k(int(k));
    const bool encoded = run_jobs(uint32_t(chunks.size()), [&](uint32_t i) {
        const Chunk &c = chunks[i];
        const Block &b = head->blocks_[c.block];
        const uint64_t dense = pitch * c.rows, records = uint64_t{c.rows} * f11::kRecK;
        std::vector<uint8_t> packed(dense + records), exceptions;
        if (!f11::encode_k(source(c), int(c.rows), int(k), packed.data(), exceptions, c.before) ||
            exceptions.size() != c.exceptions) return false;
        memcpy(base + b.weights + pitch * c.first, packed.data(), dense);
        memcpy(base + b.weights + pitch * b.rows + uint64_t{c.first} * f11::kRecK, packed.data() + dense, records);
        if (!exceptions.empty()) memcpy(base + b.exceptions + c.before, exceptions.data(), exceptions.size());
        return true;
    });
    if (!encoded) return refuse(err, "a row has too many exceptions for F11");
    for (size_t i = 0; i < head->blocks_.size(); ++i) {
        // What lies between a block's parts and after its exceptions.
        const Block &b = head->blocks_[i];
        const uint64_t end = b.weights + (pitch + f11::kRecK) * b.rows, tail = b.exceptions + b.exception_bytes;
        const uint64_t next = i + 1 < head->blocks_.size() ? head->blocks_[i + 1].weights : at;
        memset(base + end, 0, b.exceptions - end);
        memset(base + tail, 0, next - tail);
        const F11KBinding binding{b.weights, int32_t(b.rows), int32_t(k), 0, b.exception_bytes};
        if (!d.bind_f11_k_block(head->buffer_, binding, F11KBlockCheck::kRecords, err)) return false;
    }
    out = std::move(head);
    return true;
}

void PackedHead::row(uint32_t r, uint16_t *words) const {
    const Block &b = blocks_[r / blocks_.front().rows];  // all but the last have as many rows
    const auto *base = static_cast<const uint8_t *>(buffer_.contents());
    const uint64_t pitch = f11::row_bytes_k(int(k_));
    const uint8_t *packed = base + b.weights + pitch * (r - b.first), *exceptions = base + b.exceptions;
    f11::RecK rec;
    memcpy(&rec, base + b.weights + pitch * b.rows + uint64_t{r - b.first} * f11::kRecK, sizeof rec);
    uint32_t start = rec.start;
    for (uint32_t j = 0; j < 8; ++j) {
        uint32_t at = start;  // of thread j's next exception
        if (j < 7) start += rec.cnt[j];
        for (uint32_t s = 0; s < k_ / f11::kSegVals; ++s) {
            const uint8_t *segment = packed + uint64_t{s} * f11::kSegBytesK;
            uint32_t codes[7] = {};
            memcpy(codes, segment + f11::kSegVals + 24 * j, 24);
            for (uint32_t g = 0; g < 16; ++g) {
                uint32_t raw, near[2], out[2];
                memcpy(&raw, segment + (g / 4 * 8 + j) * 16 + g % 4 * 4, 4);
                memcpy(near, exceptions + (at & ~3u), 8);
                const uint32_t four = f11::fsr(codes[g * 12 / 32], codes[g * 12 / 32 + 1], g * 12 % 32) & 0xfffu;
                f11::dec4(raw, four, rec.base * 0x01010101u, near[0], near[1], at, out[0], out[1]);
                memcpy(words + s * f11::kSegVals + g * 32 + j * 4, out, 8);
            }
        }
    }
}

bool PackedHead::encode(const Dispatcher &d, CommandBatch &batch, uint32_t rows, uint32_t columns, const DeviceSpan &input,
                        const DeviceSpan &output, ComputeError &err) const {
    if (!input.buffer || !output.buffer || !rows || rows > rows_ || !columns || columns > 8)
        return refuse(err, "invalid projection");
    const uint64_t vec = uint64_t{k_} * 2;
    const ProjectionBuffers buffers{&buffer_, &buffer_, input.buffer, output.buffer, nullptr};
    for (size_t i = 0; i < blocks_.size() && blocks_[i].first < rows; ++i) {
        const Block &b = blocks_[i];
        if (b.first + b.rows > rows) return refuse(err, "the prefix ends inside a block");
        ProjectionView views[8];
        const ProjectionView *each[8];
        for (uint32_t c = 0; c < columns; ++c) {
            ProjectionView &v = views[c];
            each[c] = &v;
            v.expert_id = uint32_t(i);
            v.rows = int32_t(b.rows), v.k = int32_t(k_), v.layout = WeightLayout::kF11K;
            v.weights = buffer_.slice(b.weights, b.exceptions - b.weights);
            v.exception_mode = ExceptionBindingMode::kBoundedWindow;
            v.exceptions = buffer_.slice(b.exceptions, b.exception_bytes + f11_k_records_overrun_bytes(v.k));
            v.exception_length = b.exception_bytes;
            v.input = input.buffer->slice(input.offset_bytes + c * vec, vec);
            v.output_bf16 = output.buffer->slice(output.offset_bytes + (uint64_t{c} * rows + b.first) * 2, uint64_t{b.rows} * 2);
            v.output_flags = kOutputBf16;
        }
        if (columns == 1 ? !d.encode_gemv(batch, views[0], buffers, {F11DecodeKind::kDec4Words, 0}, err)
                         : !d.encode_gemv_f11_columns(batch, each, columns, buffers, err)) return false;
    }
    return true;
}

bool pack_head(const Dispatcher &device, DecodeWeights &weights, ComputeError &err) {
    const auto it = weights.resident.find("lm_head.weight");
    const ModelShape &s = weights.shape;
    if (it == weights.resident.end() || it->second.bytes() != uint64_t{s.vocab} * s.hidden * 2)
        return refuse(err, "lm_head is not staged");
    // The smallest prefix a draft scores is also the step between prefixes.
    const uint32_t step = std::min(reference::draft_rows(s, {}), s.vocab);
    if (!PackedHead::pack(device, static_cast<const uint16_t *>(it->second.contents()), s.vocab, s.hidden, step, weights.head, err))
        return false;
    weights.resident.erase(it);
    return true;
}

}  // namespace stbl::models::qwen4_moe::metal
