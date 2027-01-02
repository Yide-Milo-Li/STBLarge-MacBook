// encode_projection_columns without a GPU: the encoders of dense.cpp over a CPU stand-in of the
// dispatcher. The stand-in checks views with validate.cpp as dispatcher.mm does and computes
// every projection with the ordered reference, so this covers the choice of kernel, the refusals
// and the order of the dispatches. The shaders are test_dense's to check.

#include <functional>
#include <iostream>

#include "column_layout_checks.h"
#include "metal/compute/validate.h"

namespace stbl::metal::compute {

struct DeviceBuffer::Impl {
    BufferId id = kInvalidBufferId;
    std::vector<uint8_t> bytes;
};

DeviceBuffer::DeviceBuffer() = default;
DeviceBuffer::~DeviceBuffer() = default;
bool DeviceBuffer::valid() const { return impl_ != nullptr; }
BufferId DeviceBuffer::id() const { return impl_ ? impl_->id : kInvalidBufferId; }
uint64_t DeviceBuffer::bytes() const { return impl_ ? impl_->bytes.size() : 0; }
void *DeviceBuffer::contents() const { return impl_ ? impl_->bytes.data() : nullptr; }
BufferSlice DeviceBuffer::slice(uint64_t offset_bytes, uint64_t length_bytes) const {
    return {id(), bytes(), offset_bytes, length_bytes};
}

struct CommandBatch::Impl {
    std::vector<std::function<void()>> work;  // run by commit, in the order it was encoded
    bool failed = false;
};

CommandBatch::CommandBatch() = default;
CommandBatch::~CommandBatch() = default;
uint32_t CommandBatch::dispatches() const { return impl_ ? static_cast<uint32_t>(impl_->work.size()) : 0; }

struct Dispatcher::Impl {
    DeviceCapabilities caps;
    CompilerSettings settings;
    std::string dense_sha256;
    bool tiles = false;
};

namespace {

BufferId last_buffer = 0;
std::vector<std::string> encoded;  // the kernel of every accepted dispatch

bool refuse(ComputeError &err, const char *field, const char *why) {
    err.field = field;
    err.message = why;
    return false;
}

std::function<void()> projection(const DeviceBuffer &w, uint64_t w_offset, const DeviceBuffer &x, uint64_t x_offset,
                                 const DeviceBuffer &y, uint64_t y_offset, uint32_t rows, uint32_t k, uint32_t columns) {
    const auto at = [](const DeviceBuffer &b, uint64_t offset) {
        return reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(b.contents()) + offset);
    };
    return [=, weights = at(w, w_offset), input = at(x, x_offset), output = at(y, y_offset)] {
        std::vector<float> sums(rows);
        for (uint32_t c = 0; c < columns; ++c) {
            gemv_bf16_ref(weights, static_cast<int32_t>(rows), static_cast<int32_t>(k), input + size_t{c} * k,
                          sums.data(), output + size_t{c} * rows);
        }
    };
}

}  // namespace

Dispatcher::Dispatcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dispatcher::~Dispatcher() = default;

// The stand-in reads no shader. It takes the name of the device and the hash of the dense
// library in place of the two paths, under the compiler settings of the M5 Pro measurements.
bool Dispatcher::create(const std::string &device, const std::string &dense_sha256, std::unique_ptr<Dispatcher> &out,
                        ComputeError &) {
    auto impl = std::make_unique<Impl>();
    impl->caps.name = device;
    impl->caps.thread_execution_width = 32;
    impl->caps.has_unified_memory = true;
    impl->settings.language_version = "MTLLanguageVersion3_2";
    impl->settings.math_mode = "MTLMathModeSafe";
    impl->settings.math_floating_point_functions = "MTLMathFloatingPointFunctionsPrecise";
    impl->dense_sha256 = dense_sha256;
    out.reset(new Dispatcher(std::move(impl)));
    return true;
}

const DeviceCapabilities &Dispatcher::device_caps() const { return impl_->caps; }
const CompilerSettings &Dispatcher::compiler_settings() const { return impl_->settings; }
std::string Dispatcher::library_sha256(const std::string &name) const {
    return name == kDenseLibrary ? impl_->dense_sha256 : name == kBf16TilesLibrary && impl_->tiles ? "loaded" : "";
}
// The stand-in loads the tile kernels by name alone.
bool Dispatcher::load_library(const std::string &name, const std::string &, ComputeError &) {
    impl_->tiles |= name == kBf16TilesLibrary;
    return true;
}

bool Dispatcher::alloc_shared(uint64_t bytes, DeviceBuffer &out, ComputeError &) const {
    out.impl_ = std::make_unique<DeviceBuffer::Impl>();
    out.impl_->id = ++last_buffer;
    out.impl_->bytes.resize(bytes);
    return true;
}

bool Dispatcher::begin_batch(CommandBatch &batch, ComputeError &) const {
    batch.impl_ = std::make_unique<CommandBatch::Impl>();
    return true;
}

bool Dispatcher::encode_kernel(CommandBatch &batch, const std::string &library, const std::string &function,
                               const KernelBuffer *buffers, size_t count, const void *params, size_t param_bytes,
                               KernelGrid, ComputeError &err) const {
    auto &b = *batch.impl_;
    if (b.failed) return refuse(err, "batch", "an earlier encode failed");
    b.failed = true;  // until every check has passed
    if (count != 3) return refuse(err, "arguments", "the stand-in runs BF16 projections only");
    for (size_t i = 0; i < count; ++i) {
        if (!buffers[i].buffer) return refuse(err, "buffer", "null DeviceBuffer");
        if (!validate_buffer_slice(buffers[i].slice, 1, 4, "buffer", err)) return false;
    }
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < count; ++j) {
            if (i != j && buffers[i].write && slices_overlap(buffers[i].slice, buffers[j].slice))
                return refuse(err, "overlap", "dispatch output overlaps another argument");
        }
    }
    uint32_t shape[3] = {0, 0, 1};  // rows, k and, for the shared read, the columns
    if (param_bytes > sizeof shape) return refuse(err, "arguments", "unknown parameters");
    memcpy(shape, params, param_bytes);
    if (library == kBf16TilesLibrary) shape[2] = static_cast<uint32_t>(std::stoul(function.substr(function.rfind('c') + 1)));  // each width is a kernel
    b.work.push_back(projection(*buffers[0].buffer, buffers[0].slice.offset_bytes, *buffers[1].buffer,
                                buffers[1].slice.offset_bytes, *buffers[2].buffer, buffers[2].slice.offset_bytes,
                                shape[0], shape[1], shape[2]));
    encoded.push_back(function);
    b.failed = false;
    return true;
}

bool Dispatcher::encode_gemv(CommandBatch &batch, const ProjectionView &v, const ProjectionBuffers &bufs,
                             const F11GemvVariant &, ComputeError &err) const {
    auto &b = *batch.impl_;
    if (b.failed) return refuse(err, "batch", "an earlier encode failed");
    if (!validate_projection_view(v, err)) {
        b.failed = true;
        return false;
    }
    b.work.push_back(projection(*bufs.weights, v.weights.offset_bytes, *bufs.input, v.input.offset_bytes,
                                *bufs.output_bf16, v.output_bf16.offset_bytes, static_cast<uint32_t>(v.rows),
                                static_cast<uint32_t>(v.k), 1));
    encoded.push_back("gemv_bf16_k_view");
    return true;
}

bool Dispatcher::commit(CommandBatch &batch, ComputeError &err) const {
    if (batch.impl_->failed) return refuse(err, "batch", "an encode failed");
    for (const auto &run : batch.impl_->work) run();
    return true;
}

bool Dispatcher::wait(CommandBatch &batch, GemvTiming &timing, ComputeError &) const {
    timing.dispatches = batch.dispatches();
    return true;
}

}  // namespace stbl::metal::compute

namespace {

using namespace column_layout_checks;

// An aligned view keeps the kernel measured for its shape, once a column.
void measured_kernels(const Dispatcher &d) {
    const struct { uint32_t rows, k; const char *kernel; } shapes[] = {
        {4, 8192, "gemv_bf16_pairs"},      {256, 8192, "gemv_bf16_pairs"},  {32, 2048, "gemv_bf16_pairs"},
        {8192, 256, "gemv_bf16_pairs_short"}, {512, 512, "gemv_bf16_k_view"}, {8, 64, "gemv_bf16_rows"},
    };
    for (const auto &s : shapes) {
        ComputeError err;
        DeviceBuffer w, x, y;
        CommandBatch batch;
        ready(d.alloc_shared(uint64_t{s.rows} * s.k * 2, w, err) && d.alloc_shared(uint64_t{8} * s.k * 2, x, err) &&
              d.alloc_shared(uint64_t{8} * s.rows * 2, y, err) && d.begin_batch(batch, err), err);
        encoded.clear();
        ready(encode_projection_columns(d, batch, {s.rows, s.k, {&w, 0}, {&x, 0}, {&y, 0}, {}}, 8, err), err);
        expect(encoded == std::vector<std::string>(8, s.kernel), shape_name(s.rows, s.k) + " left its measured kernel");
    }
    std::cout << "PASS measured kernels\n";
}

// The first width that runs each matrix of a production forward with the tile kernels, 0 for
// none, as measured on the M5 Pro (docs/metal/results.md).
void tile_selection(const Dispatcher &d, bool measured) {
    const struct { uint32_t rows, k, from; } shapes[] = {
        {1, 2048, 2},    {4, 8192, 0},    {32, 2048, 0},   {256, 2048, 0},  {256, 8192, 0},
        {512, 2048, 6},  {640, 2048, 5},  {1024, 2048, 5}, {2048, 512, 4},  {2048, 2048, 3},
        {2048, 4096, 3}, {4096, 2048, 2}, {8192, 256, 2},  {8192, 2048, 2}, {248320, 2048, 2},
    };
    for (const auto &s : shapes)
        for (uint32_t n = 1; n <= 8; ++n)
            expect(selects_bf16_tiles(d, s.rows, s.k, n) == (s.from && n >= s.from),
                   shape_name(s.rows, s.k) + " selection at width " + std::to_string(n));
    // A prefill tile of 16 shares the reads of two more matrices. Between 8 and 16 there is no kernel.
    for (const auto &s : shapes) {
        expect(selects_bf16_tiles(d, s.rows, s.k, kWideColumns) == (s.rows == 1 || s.rows >= 256), shape_name(s.rows, s.k) + " selection at width 16");
        for (uint32_t n = 9; n < kWideColumns; ++n) expect(!selects_bf16_tiles(d, s.rows, s.k, n), "a width without a kernel");
    }
    ComputeError err;
    DeviceBuffer w, x, y;
    ready(d.alloc_shared(uint64_t{2048} * 2048 * 2, w, err) && d.alloc_shared(16 * 2048 * 2, x, err) &&
          d.alloc_shared(16 * 2048 * 2, y, err), err);
    const auto kernels = [&](uint32_t rows, uint32_t n) {
        CommandBatch batch;
        ready(d.begin_batch(batch, err), err);
        encoded.clear();
        ready(encode_projection_columns(d, batch, {rows, 2048, {&w, 0}, {&x, 0}, {&y, 0}, {}}, n, err), err);
        return encoded;
    };
    using Names = std::vector<std::string>;
    expect(kernels(2048, 4) == Names{"gemv_bf16_lanes_c4"}, "lanes through width four");
    expect(kernels(2048, 5) == Names{"gemv_bf16_tile8_c5"}, "tiles from width five");
    expect(kernels(1024, 4) == (measured ? Names(4, "gemv_bf16_k_view") : Names{"gemv_bf16_columns"}), "a matrix below the limit");
    expect(kernels(1024, 5) == Names{"gemv_bf16_tile8_c5"}, "the lower limit from width five");
    // More than eight columns without a kernel of their own run as eight and the rest.
    expect(kernels(2048, 16) == Names{"gemv_bf16_tile16_c16"}, "one read for sixteen columns");
    expect(kernels(2048, 11) == Names{"gemv_bf16_tile8_c8", "gemv_bf16_lanes_c3"}, "eight columns and the rest");
    expect(kernels(128, 16) == (measured ? Names(16, "gemv_bf16_k_view") : Names(2, "gemv_bf16_columns")), "sixteen columns of a small matrix");
    // Offsets of 8 bytes and an odd row count are fine for the tiles.
    expect(run_layout(d, 1, 2048, 2, 8, 8, 4) == 1 && run_layout(d, 2049, 512, 4, 8, 8, 4) == 1 &&
           run_layout(d, 2049, 512, 8, 8, 8, 4) == 1 && run_layout(d, 2049, 512, 16, 8, 8, 4) == 1 &&
           run_layout(d, 2049, 512, 9, 8, 8, 4) == 2, "tile layouts");
    // The refusals are the same whichever kernel a view gets.
    CommandBatch batch;
    ready(d.begin_batch(batch, err), err);
    expect(!encode_projection_columns(d, batch, {2048, 2048, {&w, 0}, {&x, 0}, {&x, 2048 * 2}, {}}, 8, err) &&
           batch.dispatches() == 0 && !d.commit(batch, err), "an output over an input");
    // Each half is legal alone, and the first would overwrite an input of the second.
    ready(d.begin_batch(batch, err), err);
    expect(!encode_projection_columns(d, batch, {128, 2048, {&w, 0}, {&x, 0}, {&x, 8 * 2048 * 2}, {}}, 9, err) &&
           batch.dispatches() == 0 && err.field == "overlap", "an output over the input of the second half");
    ready(d.begin_batch(batch, err), err);
    expect(!encode_projection_columns(d, batch, {2048, 2048, {&w, 0}, {&x, 0}, {}, {&y, 0}}, 8, err) && err.field == "output",
           "an FP32 output");
    std::cout << "PASS tile selection\n";
}

}  // namespace

int main() try {
    const struct { const char *device, *dense_sha256; bool measured; } profiles[] = {
        {"Apple M5 Pro", kDensePairsSha256, true},
        {"Apple M5 Pro", "another build of the dense library", false},
        {"Apple M4 Max", kDensePairsSha256, false},
    };
    for (const auto &p : profiles) {
        ComputeError err;
        std::unique_ptr<Dispatcher> d;
        ready(Dispatcher::create(p.device, p.dense_sha256, d, err), err);
        expect(splits_projection_columns(*d, 512) == p.measured, "measured profile");
        std::cout << p.device << (p.measured ? ", one dispatch a column\n" : ", shared read\n");
        column_layout_cases(*d);
        if (p.measured) measured_kernels(*d);
        // The tiles run wherever their library is loaded. Without it nothing above selects them.
        ready(d->load_library(kBf16TilesLibrary, "", err), err);
        column_layout_cases(*d);
        tile_selection(*d, p.measured);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAILED " << e.what() << "\n";
    return 1;
}
