// Exercise every group width even when a checkpoint's routes rarely repeat.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

#include "metal/compute/benchmark_lock.h"
#include "metal/compute/dispatcher.h"
#include "metal/compute/reference.h"
#include "metal/compute/validate.h"
#include "models/qwen4_moe/metal/packed_head.h"
#include "routed_fixtures.h"

using namespace stbl::metal::compute;

namespace {

void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

void check(Dispatcher &d, ExceptionBindingMode mode) {
    constexpr uint32_t rows = 12, k = 1024, width = 8;
    constexpr uint64_t base = 13, start = 16;
    std::vector<uint16_t> dense(rows * k);
    for (size_t i = 0; i < dense.size(); ++i) dense[i] = fixtures::routed_weight(fixtures::mix64(i), 0.19);
    std::vector<uint8_t> packed(f11::expert_block_bytes(rows, k)), list(base);
    require(f11::encode_k(dense.data(), rows, k, packed.data(), list, 0) && list.size() > base, "missing exceptions");
    const auto length = list.size() - base;
    const auto skip = mode == ExceptionBindingMode::kGlobalList ? 0u : base;
    list.resize(list.size() + f11_k_records_overrun_bytes(k) + f11::kSlack);
    ComputeError err;
    DeviceBuffer w, esc, work, spare;
    const uint64_t input_bytes = width * k * 2, stride = rows * 6 + 8;
    if (!d.alloc_shared(start + packed.size(), w, err) || !d.alloc_shared(start + list.size() - skip, esc, err) ||
        !d.alloc_shared(input_bytes + width * stride, work, err) || !d.alloc_shared(k * 2, spare, err)) throw std::runtime_error(err.format());
    std::memcpy(static_cast<uint8_t *>(w.contents()) + start, packed.data(), packed.size());
    std::memcpy(static_cast<uint8_t *>(esc.contents()) + start, list.data() + skip, list.size() - skip);
    auto *bytes = static_cast<uint8_t *>(work.contents());
    auto *inputs = reinterpret_cast<uint16_t *>(bytes);
    for (unsigned i = 0; i < width * k; ++i) inputs[i] = fixtures::routed_weight(fixtures::mix64(99 + i), 0.03);

    const F11KBinding binding{start, rows, k, base, length};
    const auto bind = [&] { return d.bind_f11_k_block(w, binding, F11KBlockCheck::kRecords, err); };
    if (!bind()) throw std::runtime_error(err.format());
    const ProjectionBuffers bufs{&w, &esc, &work, &work, &work};
    ProjectionView v[width];
    const ProjectionView *columns[width];
    for (unsigned i = 0; i < width; ++i) {
        auto &c = v[i];
        columns[i] = &c;
        c.rows = rows;
        c.k = k;
        c.layout = WeightLayout::kF11K;
        c.weights = w.slice(start, packed.size());
        c.exception_mode = mode;
        c.exception_base = base;
        c.exception_length = length;
        c.exceptions = esc.slice(start, esc.bytes() - start);
        c.input = work.slice(((5 * i + 1) % width) * k * 2, k * 2);
        c.route_rank = (3 * i + 7) % width;
        const auto at = input_bytes + c.route_rank * stride;
        c.output_bf16 = work.slice(at, rows * 2);
        c.output_f32 = work.slice(at + rows * 2, rows * 4);
        c.output_flags = kOutputBf16 | kOutputF32;
    }

    CommandBatch batch;
    const auto begin = [&] {
        if (!d.begin_batch(batch, err)) throw std::runtime_error(err.format());
    };
    const auto encode = [&](unsigned count) { return d.encode_gemv_f11_columns(batch, columns, count, bufs, err); };
    const auto reject = [&](unsigned n, const char *field) {
        begin();
        // Leave a valid link in the batch so commit cannot just reject an empty batch.
        if (!d.encode_gemv(batch, v[width - 1], bufs, {F11DecodeKind::kDec4Words, 0}, err))
            throw std::runtime_error(err.format());
        require(!encode(n) && err.field == field, "expected rejection in " + std::string(field));
        require(!d.commit(batch, err) && err.field == "batch", "submitted a failed encode");
    };
    reject(1, "columns");
    reject(9, "columns");
    const auto good = v[1];
    v[1].physical_slot++;
    reject(2, "columns");
    v[1] = good;
    v[1].weights.offset_bytes = 0;
    reject(2, "columns");
    v[1] = good;
    v[1].input.buffer_id = esc.id();
    reject(2, "input");
    v[1] = good;
    ++v[1].exception_base;
    reject(2, "columns");
    v[1] = good;
    v[1].output_f32 = v[0].output_f32;
    reject(2, "overlap");
    v[1] = good;
    v[1].output_bf16.offset_bytes = v[0].input.offset_bytes;
    reject(2, "overlap");
    v[1] = good;
    const auto full = v[0].exceptions.length_bytes;
    v[0].exceptions.length_bytes = v[1].exceptions.length_bytes = base - skip + length + f11::kSlack;
    reject(2, "exceptions");
    v[0].exceptions.length_bytes = v[1].exceptions.length_bytes = full;
    begin();
    if (!encode(2) || !bind()) throw std::runtime_error(err.format());
    require(!d.commit(batch, err) && err.field == "f11_binding", "stale binding committed");

    for (unsigned n = 2; n <= width; ++n) {
        const auto reset = [&] { std::memset(bytes + input_bytes, 0xa5, width * stride); };
        GemvTiming timing;
        reset();
        begin();
        for (unsigned i = 0; i < n; ++i)
            if (!d.encode_gemv(batch, v[i], bufs, {F11DecodeKind::kDec4Words, 0}, err)) throw std::runtime_error(err.format());
        if (!d.commit(batch, err) || !d.wait(batch, timing, err)) throw std::runtime_error(err.format());
        // Include the inputs. An unused column has zero offsets, so a write for it lands there.
        const std::vector<uint8_t> expected(bytes, bytes + work.bytes());
        reset();
        begin();
        if (!encode(n) || !d.commit(batch, err)) throw std::runtime_error(err.format());
        require(!bind() && err.field == "in_flight", "rebound an in-flight group");
        // The ranges that guard a submission also place the barriers inside a batch.
        // A column left out of them would let the next wave race this one.
        for (unsigned i = 0; i < n; ++i) {
            for (const auto &held : {v[i].input, v[i].output_bf16, v[i].output_f32}) {
                auto writer = v[i];
                writer.input = spare.slice(0, k * 2);
                writer.output_bf16 = work.slice(held.offset_bytes, rows * 2);
                writer.output_flags = kOutputBf16;
                CommandBatch rival;
                if (!d.begin_batch(rival, err) ||
                    !d.encode_gemv(rival, writer, {&w, &esc, &spare, &work, nullptr}, {F11DecodeKind::kDec4Words, 0}, err))
                    throw std::runtime_error(err.format());
                require(!d.commit(rival, err) && err.field == "in_flight",
                        "column " + std::to_string(i) + " of " + std::to_string(n) + " has an unguarded range");
            }
        }
        if (!d.wait(batch, timing, err)) throw std::runtime_error(err.format());
        require(timing.dispatches == 1, "group did not run as one projection");
        require(!std::memcmp(bytes, expected.data(), expected.size()),
                "BF16, FP32, inputs or padding changed at width " + std::to_string(n));
    }
}

// The output head in blocks: every prefix of whole blocks at every width, against the host reference.
void check_head(Dispatcher &d) {
    using stbl::models::qwen4_moe::metal::PackedHead;
    constexpr uint32_t rows = 2 * 1024 + 516, k = 512, step = 1024, width = 8;
    std::vector<uint16_t> dense(size_t{rows} * k);
    for (size_t i = 0; i < dense.size(); ++i) dense[i] = fixtures::routed_weight(fixtures::mix64(i + 7), 0.19);
    uint16_t maximum = 0;
    for (const uint16_t w : dense) maximum = std::max<uint16_t>(maximum, w & 0x7fff);
    ComputeError err;
    std::shared_ptr<const PackedHead> head;
    if (!PackedHead::pack(d, dense.data(), rows, k, step, head, err)) throw std::runtime_error(err.format());
    require(head->maximum() == maximum && head->bytes() < dense.size() * 2, "packed head size or maximum");
    std::shared_ptr<const PackedHead> none;
    require(!PackedHead::pack(d, dense.data(), rows - 2, k, step, none, err) && !none && err.field == "head", "packed a partial group");

    constexpr uint64_t guard = 16;
    DeviceBuffer x, y;
    if (!d.alloc_shared(guard + width * k * 2, x, err) || !d.alloc_shared(2 * guard + uint64_t{width} * rows * 2, y, err))
        throw std::runtime_error(err.format());
    auto *in = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(x.contents()) + guard);
    for (unsigned i = 0; i < width * k; ++i) in[i] = fixtures::routed_weight(fixtures::mix64(1234 + i), 0.03);
    std::vector<uint16_t> want(size_t{width} * rows);
    std::vector<float> sums(rows);
    for (unsigned c = 0; c < width; ++c) gemv_bf16_ref(dense.data(), rows, k, in + c * k, sums.data(), want.data() + size_t{c} * rows);
    for (const uint32_t prefix : {step, 2 * step, rows}) {
        for (unsigned n = 1; n <= width; ++n) {
            std::memset(y.contents(), 0xa5, y.bytes());
            CommandBatch batch;
            GemvTiming timing;
            if (!d.begin_batch(batch, err) || !head->encode(d, batch, prefix, n, {&x, guard}, {&y, guard}, err) ||
                !d.commit(batch, err) || !d.wait(batch, timing, err)) throw std::runtime_error(err.format());
            const auto *out = static_cast<const uint8_t *>(y.contents());
            const std::string label = "head prefix " + std::to_string(prefix) + " width " + std::to_string(n);
            for (unsigned c = 0; c < n; ++c)
                require(!std::memcmp(out + guard + uint64_t{c} * prefix * 2, want.data() + size_t{c} * rows, prefix * 2), label);
            const auto intact = [](uint8_t b) { return b == 0xa5; };
            require(std::all_of(out, out + guard, intact) && std::all_of(out + guard + uint64_t{n} * prefix * 2, out + y.bytes(), intact),
                    label + " bounds");
        }
    }
    CommandBatch batch;
    if (!d.begin_batch(batch, err)) throw std::runtime_error(err.format());
    require(!head->encode(d, batch, step + 4, 1, {&x, guard}, {&y, guard}, err) && err.field == "head", "a prefix inside a block");
}

// A valid source that lost its entry must fail the load. Once accepted, only a forward with a
// repeated expert would notice, and the name could not be loaded again.
void check_entry(Dispatcher &d, const std::string &shader, const std::string &scratch) {
    std::ifstream in(shader, std::ios::binary);
    std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::string entry = "kernel void gemv_f11_columns(", renamed = "kernel void gemv_f11_renamed(";
    const auto at = source.find(entry);
    require(at != std::string::npos && source.find(entry, at + 1) == std::string::npos, "expected one grouped entry");
    std::ofstream(scratch, std::ios::binary) << source.replace(at, entry.size(), renamed);
    ComputeError err;
    const bool accepted = d.load_library(Dispatcher::kF11ColumnsLibrary, scratch, err);
    require(!accepted && err.field == "kernel_function" && err.message.find("gemv_f11_columns") != std::string::npos,
            "a grouped library without its entry: " + (accepted ? "accepted" : err.format()));
    require(d.library_sha256(Dispatcher::kF11ColumnsLibrary).empty(), "a refused library was published");
    // The requirement belongs to that name. Any other library still takes the same source.
    if (!d.load_library("f11_renamed", scratch, err)) throw std::runtime_error(err.format());
    std::remove(scratch.c_str());
}

}  // namespace

int main(int argc, char **argv) try {
    require(argc == 3, "usage: test_f11_column_views kernels.metal kernels_f11_columns.metal");
    stbl::metal::BenchmarkLock lock;
    if (!lock.acquire(stbl::metal::BenchmarkLock::Use::Checkpoint)) return 75;
    std::unique_ptr<Dispatcher> d;
    ComputeError err;
    if (!Dispatcher::create(argv[1], "", d, err)) throw std::runtime_error(err.format());
    check_entry(*d, argv[2], std::string(argv[0]) + ".renamed.metal");
    if (!d->load_library(Dispatcher::kF11ColumnsLibrary, argv[2], err)) throw std::runtime_error(err.format());
    check(*d, ExceptionBindingMode::kGlobalList);
    check(*d, ExceptionBindingMode::kBoundedWindow);
    check_head(*d);
    std::cout << "PASS F11 columns 2..8, BF16/FP32, sparse offsets, both exception modes, binding guards, the entry and the output head\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
