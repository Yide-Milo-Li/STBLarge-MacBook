#pragma once

// The layouts encode_projection_columns must accept and refuse, on any device. test_dense runs
// them on the GPU and test_dense_host on a CPU stand-in of the dispatcher.

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/compute/dense.h"
#include "metal/compute/reference.h"

namespace column_layout_checks {

using namespace stbl::metal::compute;

inline void expect(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

inline void ready(bool ok, const ComputeError &err) { expect(ok, "column layouts " + err.format()); }

inline std::string shape_name(uint32_t rows, uint32_t k) { return std::to_string(rows) + "x" + std::to_string(k); }

// Two columns of a square matrix, so an input and an output vector have the same size. Every
// view here is valid for column 0 on its own.
inline void refused_layouts(const Dispatcher &d) {
    for (const uint32_t n : {512u, 32u}) {  // a K512 projection and one of the other shapes
        const uint64_t vec = uint64_t{n} * 2, matrix = n * vec;
        ComputeError err;
        DeviceBuffer w, x, y;
        ready(d.alloc_shared(matrix + 2 * vec, w, err), err);
        ready(d.alloc_shared(4 * vec, x, err), err);
        ready(d.alloc_shared(2 * vec, y, err), err);
        const struct {
            const char *name;
            DeviceSpan weights, input, output;
            const char *field;
        } cases[] = {
            {"output over the second input", {&w, 0}, {&x, 0}, {&x, vec}, "overlap"},
            {"second output over the first input", {&w, 0}, {&x, vec}, {&x, 0}, "overlap"},
            {"second output over the weights", {&w, vec}, {&x, 0}, {&w, 0}, "overlap"},
            {"second output past the buffer", {&w, 0}, {&x, 0}, {&x, 3 * vec}, "buffer"},
            {"second input past the buffer", {&w, 0}, {&x, 3 * vec}, {&y, 0}, "buffer"},
        };
        for (const auto &c : cases) {
            const std::string label = shape_name(n, n) + " " + c.name;
            memset(w.contents(), 0, w.bytes());
            auto *identity = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(w.contents()) + c.weights.offset_bytes);
            for (uint32_t i = 0; i < n; ++i) identity[size_t{i} * n + i] = 0x3f80;
            // Vectors of 1, 2, 3 and 4: one computed from an overwritten input is a wrong constant.
            std::vector<uint16_t> before;
            for (const uint16_t value : {0x3f80, 0x4000, 0x4040, 0x4080}) before.insert(before.end(), n, value);
            memcpy(x.contents(), before.data(), x.bytes());

            CommandBatch batch;
            ready(d.begin_batch(batch, err), err);
            expect(!encode_projection_columns(d, batch, {n, n, c.weights, c.input, c.output, {}}, 2, err), label + " accepted");
            expect(err.field == c.field, label + " refused as " + err.format());
            expect(batch.dispatches() == 0, label + " found after a column was encoded");
            expect(!d.commit(batch, err), label + " left a batch that commits");
            expect(!memcmp(x.contents(), before.data(), x.bytes()), label + " changed the input buffer");
        }
    }
}

// Encodes `columns` projections at the given offsets, checks the words against the ordered
// reference and the bytes around them, and returns the number of dispatches.
inline uint32_t run_layout(const Dispatcher &d, uint32_t rows, uint32_t k, uint32_t columns, uint64_t w_offset,
                           uint64_t x_offset, uint64_t y_offset) {
    const std::string label = shape_name(rows, k) + " width " + std::to_string(columns) + " offsets " +
                              std::to_string(w_offset) + " " + std::to_string(x_offset) + " " + std::to_string(y_offset);
    const auto weights = make_dense_bf16_vec(size_t{rows} * k, 2207, 0.1f);
    const auto input = make_dense_bf16_vec(size_t{columns} * k, 2208, 2.0f);
    const size_t out_bytes = size_t{columns} * rows * 2;
    ComputeError err;
    DeviceBuffer w, x, y;
    ready(d.alloc_shared(w_offset + weights.size() * 2, w, err), err);
    ready(d.alloc_shared(x_offset + input.size() * 2, x, err), err);
    ready(d.alloc_shared(y_offset + out_bytes + 4, y, err), err);
    memcpy(static_cast<uint8_t *>(w.contents()) + w_offset, weights.data(), weights.size() * 2);
    memcpy(static_cast<uint8_t *>(x.contents()) + x_offset, input.data(), input.size() * 2);
    memset(y.contents(), 0xee, y.bytes());

    CommandBatch batch;
    GemvTiming timing;
    ready(d.begin_batch(batch, err), err);
    const GemvRowsView view{rows, k, {&w, w_offset}, {&x, x_offset}, {&y, y_offset}, {}};
    const bool taken = encode_projection_columns(d, batch, view, columns, err);
    expect(taken, label + " refused " + err.format());
    const uint32_t dispatches = batch.dispatches();
    ready(d.commit(batch, err) && d.wait(batch, timing, err), err);

    std::vector<float> sums(rows);
    std::vector<uint16_t> want(size_t{columns} * rows);
    for (uint32_t c = 0; c < columns; ++c) {
        gemv_bf16_ref(weights.data(), static_cast<int32_t>(rows), static_cast<int32_t>(k), input.data() + size_t{c} * k,
                      sums.data(), want.data() + size_t{c} * rows);
    }
    const auto *bytes = static_cast<const uint8_t *>(y.contents());
    const auto intact = [](uint8_t b) { return b == 0xee; };
    expect(!memcmp(bytes + y_offset, want.data(), out_bytes), label + " differs from the reference");
    expect(std::all_of(bytes, bytes + y_offset, intact) &&
           std::all_of(bytes + y_offset + out_bytes, bytes + y.bytes(), intact), label + " wrote outside its columns");
    return dispatches;
}

inline void accepted_layouts(const Dispatcher &d) {
    const struct { uint32_t rows, k; } shapes[] = {{16, 512}, {32, 2048}, {6, 512}, {8, 64}, {5, 512}};
    for (const auto &s : shapes) {
        const bool splits = splits_projection_columns(d, s.rows);
        // Only these shapes run as a ProjectionView: 16-byte weights and input, two-byte output.
        const bool view = s.rows % 4 == 0 && s.k % 512 == 0;
        for (const uint32_t columns : {1u, 2u, 8u}) {
            for (const uint64_t w_offset : {16, 8}) {
                for (const uint64_t x_offset : {16, 8}) {
                    const bool aligned = w_offset == 16 && x_offset == 16;
                    const uint32_t want = splits && (aligned || !view) ? columns : 1;
                    expect(run_layout(d, s.rows, s.k, columns, w_offset, x_offset, 4) == want,
                           shape_name(s.rows, s.k) + " column layout dispatch count");
                }
            }
            if (splits && view) {
                expect(run_layout(d, s.rows, s.k, columns, 16, 16, 2) == columns, "two-byte output dispatch count");
            }
        }
    }
}

inline void column_layout_cases(const Dispatcher &d) {
    refused_layouts(d);
    accepted_layouts(d);
    std::cout << "PASS column projection layouts\n";
}

}  // namespace column_layout_checks
