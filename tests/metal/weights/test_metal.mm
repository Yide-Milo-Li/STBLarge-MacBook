// Disk-to-device correctness test. The only store interface here is WeightStore.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "store.h"
#include "core/f11_format.h"

using namespace stbl::metal::weights;

namespace {
void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

void checked(bool ok, const Error &err) {
    if (!ok) throw std::runtime_error(err.format());
}

struct Decoder {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> pipeline;

    explicit Decoder(const char *path) {
        require(device && queue, "Metal device or command queue unavailable");
        NSError *error = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&error];
        if (!src) throw std::runtime_error(error.localizedDescription.UTF8String);
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:options error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        id<MTLFunction> fn = [lib newFunctionWithName:@"f11_decode_k"];
        require(fn != nil, "missing f11_decode_k in Phase 0 library");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
        require(pipeline.maxTotalThreadsPerThreadgroup >= 128, "unsupported threadgroup size");
    }

    id<MTLBuffer> buffer(uint64_t bytes) const {
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(b && b.contents, "cannot allocate shared Metal buffer");
        return b;
    }

    // Call only after the CPU decoder has validated the packed CRC, codes and row counts.
    void decode(const ExpertProjectionDescriptor &p, const uint8_t *packed, const uint8_t *exc,
                id<MTLBuffer> output) const {
        require(p.k % f11::kSegVals == 0 && uint64_t(p.rows) * 8 <= UINT32_MAX, "unsupported Metal grid");
        const auto &range = p.exception_range;
        auto weights = buffer(p.packed_bytes);
        auto exceptions = buffer(range.length + f11::kSlack);
        auto *copy = static_cast<uint8_t *>(weights.contents);
        auto *window = static_cast<uint8_t *>(exceptions.contents);
        memcpy(copy, packed, p.packed_bytes);
        if (range.length) memcpy(window, exc, range.length);
        memset(window + range.length, 0, f11::kSlack);

        // Preserve global starts in the slot. Each device copy addresses only its own window.
        auto *rec = copy + f11::dense_bytes_k(p.rows, p.k);
        for (int r = 0; r < p.rows; ++r, rec += f11::kRecK) {
            f11::RecK row;
            memcpy(&row, rec, sizeof(row));
            require(row.start >= range.offset, "exception base underflow");
            row.start -= range.offset;
            memcpy(rec, &row, sizeof(row));
        }
        require(f11::records_ok_k(copy, p.rows, p.k, 0, range.length), "invalid local records");

        struct { uint32_t rows, k; } params{uint32_t(p.rows), uint32_t(p.k)};
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        require(enc != nil, "cannot encode Metal decode");
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:exceptions offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((uint64_t(p.rows) * 8 + 127) / 128, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error ? cmd.error.localizedDescription.UTF8String : "Metal decode failed");
    }
};

// Source IDs and offsets belong to the open store. Compare BF16 bits, including NaN payloads.
void compare(const uint16_t *actual, const uint16_t *expected, const ByteRange &source,
             int k, const char *path) {
    if (!memcmp(actual, expected, source.length)) return;
    size_t i = 0;
    while (actual[i] == expected[i]) ++i;
    char detail[256];
    snprintf(detail, sizeof(detail), "%s file=%u byte=%llu row=%zu col=%zu got=0x%04x expected=0x%04x",
             path, source.file_id, (unsigned long long)(source.offset + 2 * i), i / k, i % k,
             actual[i], expected[i]);
    throw std::runtime_error(detail);
}

void check_slice(const ByteRange &whole, const ByteRange &part, uint64_t offset) {
    require(whole.file_id == part.file_id && part.offset >= whole.offset &&
            part.offset - whole.offset == offset && offset <= whole.length &&
            part.length <= whole.length - offset, "noncontiguous or out-of-bounds slice");
}

const char *source_shard(const WeightStore &store, const ByteRange &range) {
    const char *path = store.file_path(range.file_id).c_str();
    const char *sep = strrchr(path, '/');
    return sep ? sep + 1 : path;
}

struct Consumer {
    const WeightStore &store;
    const Decoder &metal;
    Error err;
    std::vector<uint8_t> packed, exceptions;
    std::vector<uint16_t> cpu, source;
    uint64_t next_exception = 0;
    std::string context;

    Consumer(const WeightStore &s, const Decoder &m) : store(s), metal(m) {}

    void reference(const ByteRange &range, uint64_t size) {
        require(range.length == size && size % 2 == 0, "invalid BF16 source range");
        source.resize(size / 2);
        checked(store.read_into(range, reinterpret_cast<uint8_t *>(source.data()), size, err), err);
    }

    void expert(const ExpertLayerCatalog &layer, uint32_t index, bool check_last_word) {
        ExpertDescriptor slot;
        context = std::string(expert_group_name(layer.group)) + " layer=" +
                  std::to_string(layer.group_layer) + " expert=" + std::to_string(index);
        checked(store.locate_expert(layer.group, layer.group_layer, index, slot, err), err);
        require(slot.group == layer.group && slot.group_layer == layer.group_layer &&
                slot.expert == index, "wrong expert descriptor");
        const auto &data = slot.slot_range;
        const auto &exc = slot.combined_exception_range;
        require(slot.projections.size() == 2 && exc.offset == next_exception &&
                data.offset == index * data.length, "unexpected slot or exception offset");
        packed.resize(data.length);
        exceptions.resize(exc.length);
        checked(store.read_into(data, packed.data(), packed.size(), err), err);
        checked(store.read_into(exc, exceptions.data(), exceptions.size(), err), err);

        uint64_t pos = 0, cursor = 0;
        for (const auto &p : slot.projections) @autoreleasepool {
            context = p.tensor_name + " expert=" + std::to_string(index);
            check_slice(data, p.packed_range, pos);
            check_slice(exc, p.exception_range, cursor);
            require(p.relative_offset == pos && p.packed_bytes == p.packed_range.length, "bad projection range");
            const auto *block = packed.data() + pos;
            const auto n = p.exception_range.length;
            const auto *window = n ? exceptions.data() + cursor : nullptr;
            reference(p.source_range, p.raw_bf16_bytes);
            cpu.resize(source.size());
            checked(store.decode_expert_projection_into(p, block, p.packed_bytes, window, n,
                                                        cpu.data(), cpu.size(), true, err), err);
            compare(cpu.data(), source.data(), p.source_range, p.k, "CPU/source");
            // Keep the owner alive while comparing through its raw contents pointer.
            __attribute__((objc_precise_lifetime)) id<MTLBuffer> output = metal.buffer(p.raw_bf16_bytes);
            auto *words = static_cast<uint16_t *>(output.contents);
            const bool gpu = p.k % f11::kSegVals == 0;
            if (gpu) {
                metal.decode(p, block, window, output);
                compare(words, cpu.data(), p.source_range, p.k, "Metal/CPU");
            } else {
                memcpy(words, cpu.data(), p.raw_bf16_bytes);
            }
            compare(words, source.data(), p.source_range, p.k, gpu ? "Metal/source" : "staged/source");
            const bool last = n && p.exception_range.offset + n == store.file_size(exc.file_id);
            if (check_last_word && last) {
                require(gpu && source.back() == 0xffff && window[n - 1] == 0xff,
                        "expected the final exception in the final Metal word");
            }
            printf("%s %s K %u %d %d %llu %llu %llu %d %u %u %s %s %llu %llu %llu\n",
                   gpu ? "metal" : "cpu_stage",
                   expert_group_name(slot.group), p.projection_index, p.rows, p.k,
                   p.packed_bytes, p.exception_range.offset, n, int(last),
                   slot.group_layer, slot.expert, p.tensor_name.c_str(), source_shard(store, p.source_range),
                   p.source_range.offset, p.source_range.length, p.packed_range.offset);
            pos += p.packed_bytes;
            cursor += n;
        }
        require(pos == data.length && cursor == exc.length, "incomplete slot read");
        next_exception += cursor;
    }

    void resident(const std::string &name) {
        context = name;
        ResidentDescriptor d;
        checked(store.locate_resident(name, d, err), err);
        require(d.tensor_name == name, "wrong resident descriptor");
        require(d.storage == ResidentStorageKind::kF11Packed, "unexpected skipped resident");
        require(d.layout == ResidentLayout::kW || d.k % f11::kSegVals != 0, "unexpected resident layout");
        reference(d.source_range, d.raw_bf16_bytes);
        packed.resize(d.packed_range.length);
        checked(store.read_into(d.packed_range, packed.data(), packed.size(), err), err);
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> stage = metal.buffer(d.raw_bf16_bytes);
        auto *words = static_cast<uint16_t *>(stage.contents);
        checked(store.decode_resident_into(d, packed.data(), packed.size(), words, source.size(), true, err), err);
        compare(words, source.data(), d.source_range, d.k, "staged/source");
        printf("cpu_stage resident %s -1 %d %d %llu 0 %llu 0 -1 -1 %s %s %llu %llu %llu\n",
               resident_layout_name(d.layout), d.rows, d.k, d.packed_range.length, d.exception_count,
               d.tensor_name.c_str(), source_shard(store, d.source_range),
               d.source_range.offset, d.source_range.length, d.packed_range.offset);
    }
};
}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 6) {
            fprintf(stderr, "usage: test_metal SUITE CKPT F11 F11RES KERNELS\n");
            return 2;
        }
        try {
            const std::string suite = argv[1];
            require(suite == "small" || suite == "qwen-shapes" || suite == "production", "unknown suite");
            auto spec = suite == "small" ? qwen4_moe_registry_spec() : qwen4_moe_production_spec();
            if (suite == "qwen-shapes") {
                // Keep the production projection order and dimensions in the reduced checkpoint.
                spec.expected_revision.clear();
                for (auto &group : spec.expert_groups) group.expected_layers = 1;
                spec.expected_experts = 2;
            }
            std::unique_ptr<WeightStore> store;
            Error err;
            checked(WeightStore::open(argv[2], {argv[3], argv[4]}, spec, store, err), err);
            Decoder metal(argv[5]);
            Consumer test(*store, metal);
            const auto &es = store->catalog().expert_store;
            printf("%s\n%llu\n", metal.device.name.UTF8String, f11::kSlack);
            printf("path group layout projection rows k packed base exceptions last "
                   "layer expert tensor shard source_offset source_bytes packed_offset\n");
            try {
                for (const auto &layer : es.layers) {
                    for (uint32_t i = 0; i < es.experts; ++i)
                        test.expert(layer, i, suite == "qwen-shapes");
                    fprintf(stderr, "PASS %s layer %u (%u slots)\n",
                            expert_group_name(layer.group), layer.group_layer, es.experts);
                }
                require(test.next_exception == es.esc_total, "incomplete exception coverage");
                for (const auto &entry : store->catalog().resident_store.entries) @autoreleasepool {
                    test.resident(entry.tensor_name);
                }
            } catch (const std::exception &e) {
                throw std::runtime_error(test.context + ": " + e.what());
            }
        } catch (const std::exception &e) {
            fprintf(stderr, "FAIL %s\n", e.what());
            return 1;
        }
    }
    return 0;
}
