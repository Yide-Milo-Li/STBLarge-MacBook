// test_gdn_columns KERNELS DENSE QWEN4 COLUMNS QWEN4_GDN_COLUMNS
// Compare every recorded vector and every retained prefix with encode_gdn.
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "metal/compute/reference.h"
#include "models/qwen4_moe/metal/forward_routes.h"
#include "models/qwen4_moe/metal/gated_residual.h"
#include "models/qwen4_moe/metal/gdn_columns.h"

using namespace stbl::metal::compute;
using namespace stbl::models::qwen4_moe::metal;

namespace {

#define REQUIRE(call) do { if (!(call)) throw std::runtime_error(std::string(#call) + " " + err.format()); } while (0)

uint8_t *data(DeviceSpan span) {
    return static_cast<uint8_t *>(span.buffer->contents()) + span.offset_bytes;
}

void refusals(Dispatcher &d, const ModelShape &s, GdnView view) {
    ComputeError err;
    CommandBatch batch;
    REQUIRE(d.begin_batch(batch, err));
    for (bool wide : {false, true}) {
        GdnView sized = view;
        sized.wide = wide;
        for (uint32_t bad : {0u, (wide ? kWideWidth : kForwardWidth) + 1}) {
            REQUIRE(!encode_gdn_columns(d, batch, s, sized, bad, err) && err.field == "columns");
            REQUIRE(!encode_gdn_fold(d, batch, s, sized, bad, err) && err.field == "keep");
        }
    }
    GdnView narrow = view;
    narrow.wide = true;  // with the scratch of eight positions
    REQUIRE(!encode_gdn_columns(d, batch, s, narrow, 1, err) && err.field == "scratch");
    REQUIRE(!encode_gdn_fold(d, batch, s, narrow, 1, err) && err.field == "scratch");
    ModelShape bad = s;
    bad.linear_dim = 48;
    GdnLayout layout;
    REQUIRE(!gdn_columns_layout(bad, layout, err) && err.field == "shape" && !layout.total_bytes);
    GdnView short_view = view;
    short_view.scratch.offset_bytes += 16;
    REQUIRE(!encode_gdn_columns(d, batch, s, short_view, 1, err) && err.field == "scratch");
    REQUIRE(!encode_gdn_fold(d, batch, s, short_view, 1, err) && err.field == "scratch");
    GdnView alias = view;
    if (alias.state.buffer->bytes() >= alias.scratch.buffer->bytes()) alias.scratch = alias.state;
    else alias.state = alias.scratch;
    REQUIRE(!encode_gdn_columns(d, batch, s, alias, 1, err) && err.field == "overlap");
    REQUIRE(!encode_gdn_fold(d, batch, s, alias, 1, err) && err.field == "overlap");
    view.out = view.state;
    REQUIRE(!encode_gdn_columns(d, batch, s, view, 1, err) && err.field == "overlap");
    view.state.offset_bytes -= 4;
    REQUIRE(!encode_gdn_fold(d, batch, s, view, 1, err) && err.field == "state");
    REQUIRE(!batch.dispatches());
}

void compare(Dispatcher &d, uint32_t hidden, uint32_t kh, uint32_t vh, uint32_t dim,
             const std::vector<uint32_t> &starts) {
    ModelShape s;
    s.hidden = hidden;
    s.key_heads = kh;
    s.value_heads = vh;
    s.linear_dim = dim;
    s.eps = 1e-6f;
    const uint32_t keys = kh * dim, values = vh * dim, ch = 2 * keys + values;
    const uint32_t n = 5 + kWideWidth, stride = s.hidden * 2;
    ComputeError err;
    GdnStateLayout state;
    GdnLayout step, eight, sixteen;
    REQUIRE(gdn_state_layout(s, state, err) && gdn_layout(s, step, err) && gdn_columns_layout(s, eight, err) &&
            gdn_columns_layout(s, sixteen, err, true));

    // Nonzero offsets and exact capacities catch accidentally binding the
    // entire buffer or using the single-position layout for a column.
    std::vector<std::unique_ptr<DeviceBuffer>> buffers;
    auto allocate = [&](size_t bytes) {
        auto &b = buffers.emplace_back(std::make_unique<DeviceBuffer>());
        REQUIRE(d.alloc_shared(16 + bytes, *b, err));
        memset(b->contents(), 0, 16 + bytes);
        return DeviceSpan{b.get(), 16};
    };
    uint64_t seed = 17;
    auto words = [&](size_t count, float scale) {
        DeviceSpan span = allocate(count * 2);
        const auto x = make_dense_bf16_vec(count, ++seed, scale);
        memcpy(data(span), x.data(), count * 2);
        return span;
    };
    GdnView view;
    view.weights = {words(ch * s.hidden, 0.2f), words(values * s.hidden, 0.3f),
                    words(vh * s.hidden, 0.5f), words(vh * s.hidden, 0.5f), words(s.hidden * values, 0.2f),
                    words(ch * 4, 0.8f), words(vh, 2.0f), words(vh, 3.0f), words(dim, 0.5f)};
    if (vh == 3) {
        // Exercise the softplus cutoff and the case where 1 + exp(x) rounds to 1.
        const uint16_t extremes[] = {f32_to_bf16_rne(32.0f), f32_to_bf16_rne(-32.0f)};
        memcpy(data(view.weights.dt_bias), extremes, sizeof extremes);
    }
    const DeviceSpan input = words(n * s.hidden, 1.0f);
    view.x = input;
    view.state = allocate(state.total_bytes);
    view.scratch = allocate(eight.total_bytes);
    view.out = allocate(kWideWidth * stride);
    const DeviceSpan wide_scratch = allocate(sixteen.total_bytes);
    refusals(d, s, view);

    CommandBatch batch;
    auto submit = [&] {
        GemvTiming timing;
        REQUIRE(d.commit(batch, err) && d.wait(batch, timing, err));
    };
    GdnView single = view;
    single.state = allocate(state.total_bytes);
    single.scratch = allocate(step.total_bytes);
    single.out = allocate(stride);
    std::vector<uint8_t> states((n + 1) * state.total_bytes), vectors(n * step.total_bytes), outputs(n * stride);
    for (uint32_t i = 0; i < n; ++i) {
        single.position = i;
        single.x.offset_bytes = input.offset_bytes + i * stride;
        REQUIRE(d.begin_batch(batch, err) && encode_gdn(d, batch, s, single, err));
        submit();
        memcpy(states.data() + (i + 1) * state.total_bytes, data(single.state), state.total_bytes);
        memcpy(vectors.data() + i * step.total_bytes, data(single.scratch), step.total_bytes);
        memcpy(outputs.data() + i * stride, data(single.out), stride);
    }

    const struct Field {
        uint64_t GdnLayout::*offset;
        uint32_t bytes;
    } fields[] = {
        {&GdnLayout::qkv, ch * 2}, {&GdnLayout::z, values * 2}, {&GdnLayout::a, vh * 2}, {&GdnLayout::b, vh * 2},
        {&GdnLayout::conv, ch * 2}, {&GdnLayout::silu, ch * 4}, {&GdnLayout::q, keys * 4}, {&GdnLayout::k, keys * 4},
        {&GdnLayout::inv_norm, 2 * kh * 4}, {&GdnLayout::funcs, vh * kGdnFunctions * 4}, {&GdnLayout::beta, vh * 2},
        {&GdnLayout::o, values * 2}, {&GdnLayout::gated, values * 2}, {&GdnLayout::inv_rms, vh * 4}, {&GdnLayout::sig, values * 4},
    };
    for (uint32_t start : starts) {
        REQUIRE(start + kWideWidth <= n);
        view.position = start;
        view.x.offset_bytes = input.offset_bytes + start * stride;
        const auto *before = states.data() + start * state.total_bytes;
        for (uint32_t width : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16}) {
            GdnView tile = view;
            tile.wide = width > kForwardWidth;
            if (tile.wide) tile.scratch = wide_scratch;
            const GdnLayout &multi = tile.wide ? sixteen : eight;
            memcpy(data(view.state), before, state.total_bytes);
            memset(data(tile.scratch), 0xa5, multi.total_bytes);
            REQUIRE(d.begin_batch(batch, err) && encode_gdn_columns(d, batch, s, tile, width, err));
            // Of the five projections, those with split columns take one dispatch a position, the others one for eight.
            const auto projection = [&](uint32_t rows) { return splits_projection_columns(d, rows) ? width : (width + 7) / 8; };
            REQUIRE(batch.dispatches() == 5 + projection(ch) + projection(values) + 2 * projection(vh) + projection(hidden));
            submit();
            REQUIRE(!memcmp(data(view.state), before, state.total_bytes));  // keep = 0
            REQUIRE(!memcmp(data(view.out), outputs.data() + start * stride, width * stride));
            for (const auto &f : fields) {
                for (uint32_t i = 0; i < width; ++i) {
                    const auto *expected = vectors.data() + (start + i) * step.total_bytes + (step.*f.offset);
                    const auto *actual = data(tile.scratch) + (multi.*f.offset) + i * f.bytes;
                    if (memcmp(actual, expected, f.bytes)) {
                        throw std::runtime_error("GDN scratch offset " + std::to_string(multi.*f.offset) +
                                                 " differs at position " + std::to_string(start + i) +
                                                 " of forward starting at " + std::to_string(start) +
                                                 " with width " + std::to_string(width));
                    }
                }
            }
            // Replay each possible decision from the same committed state.
            // A fold cannot depend on the input, output or weight spans.
            GdnView fold;
            fold.position = start;
            fold.state = view.state;
            fold.scratch = tile.scratch;
            fold.wide = tile.wide;
            for (uint32_t keep = 1; keep <= width; ++keep) {
                memcpy(data(view.state), before, state.total_bytes);
                REQUIRE(d.begin_batch(batch, err) && encode_gdn_fold(d, batch, s, fold, keep, err));
                REQUIRE(batch.dispatches() == 1);
                submit();
                REQUIRE(!memcmp(data(view.state), before + keep * state.total_bytes, state.total_bytes));
            }
        }
    }

    // Reusing scratch in the fold's batch must preserve the reads of the
    // previous forward. A subsequent single step sees only the kept prefixes.
    memset(data(view.state), 0, state.total_bytes);
    view.position = 0;
    view.x = input;
    REQUIRE(d.begin_batch(batch, err) && encode_gdn_columns(d, batch, s, view, 8, err));
    submit();
    REQUIRE(d.begin_batch(batch, err) && encode_gdn_fold(d, batch, s, view, 5, err));
    view.position = 5;
    view.x.offset_bytes += 5 * stride;
    REQUIRE(encode_gdn_columns(d, batch, s, view, 8, err));
    REQUIRE(encode_gdn_fold(d, batch, s, view, 3, err));
    single.position = 8;
    single.state = view.state;
    single.x.offset_bytes = input.offset_bytes + 8 * stride;
    REQUIRE(encode_gdn(d, batch, s, single, err));
    submit();
    REQUIRE(!memcmp(data(view.out), outputs.data() + 5 * stride, 8 * stride));
    REQUIRE(!memcmp(data(single.out), outputs.data() + 8 * stride, stride));
    REQUIRE(!memcmp(data(view.state), states.data() + 9 * state.total_bytes, state.total_bytes));
    std::cout << "PASS GDN columns dim " << dim << " heads " << kh << "/" << vh
              << " width/keep/start cases " << starts.size() * (36 + 9 + 16) << "\n";
}

}  // namespace

int main(int argc, char **argv) try {
    if (argc != 6) {
        std::cerr << "usage: test_gdn_columns KERNELS DENSE QWEN4 COLUMNS QWEN4_GDN_COLUMNS\n";
        return 2;
    }
    ComputeError err;
    std::unique_ptr<Dispatcher> d;
    REQUIRE(Dispatcher::create(argv[1], "", d, err));
    REQUIRE(load_decode_libraries(*d, argv[2], argv[3], err));
    REQUIRE(d->load_library(kColumnsLibrary, argv[4], err));
    REQUIRE(d->load_library(kQwen4GdnColumnsLibrary, argv[5], err));
    compare(*d, 64, 2, 4, 32, {0, 3, 4, 5});
    compare(*d, 64, 1, 3, 96, {2});
    compare(*d, 64, 1, 1, 128, {5});
    // Qwen4-35B dimensions also exercise the single-step K512 projections.
    compare(*d, 2048, 16, 32, 128, {5});
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
