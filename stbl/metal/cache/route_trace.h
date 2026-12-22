#pragma once

// Route traces: the routed experts of every position and main MoE layer of one generated sequence,
// in rank order, with the look-ahead router scores when the capture recorded them. The Phase 3
// cache simulator and the streaming replay read them. Real traces are captured with the Metal
// decoder (tests/metal/decode/decode.cpp) or converted from CUDA engine captures (guess_log.h);
// synthetic ones come from synth_trace.h. docs/metal/route-trace.md describes the file.
//
// File layout, little-endian, no padding between fields. Version 2 adds what a capture of the
// Metal engine knows and a converted CUDA log does not: the sample's name and each position's
// tokens. A trace without tokens is written as version 1, byte for byte as before.
//   char     magic[8]               "STBLRTRC"
//   u32      version                1 or 2
//   u32      flags                  kTraceSynthetic | kTraceLookahead1 | kTraceLookahead2
//   u32      layers, experts, top_k, first_position
//   u64      prefill_records, decode_records
//   strings  model_revision, workload, source, engine_revision, engine_switches, and in
//            version 2 sample: each a u32 byte length (at most kMaxTraceString) then that many
//            bytes, no NUL
//   f32      bias[layers][experts]  the router bias the look-ahead ranking adds (zeros if none)
//   records  prefill_records prefill records, then decode_records decode records; record r is
//            position first_position + r:
//              u32  position
//              u32  kind            0 prefill, 1 decode
//              i32  token_fed, token_chosen   version 2: the token at this position and the
//                                   greedy token after it, -1 where none was computed
//              u16  ids[layers][top_k], rank order, then zero padding to a multiple of 4 bytes
//              f32  next1[layers][experts]   if kTraceLookahead1: layer L + 1's router scores
//                                            on layer L's input, zeros for the last layer
//              f32  next2[layers][experts]   if kTraceLookahead2: the same for layer L + 2,
//                                            zeros for the last two layers
//   u32      crc32c of every byte before it

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace stbl::metal::cache {

constexpr char kTraceMagic[8] = {'S', 'T', 'B', 'L', 'R', 'T', 'R', 'C'};
constexpr uint32_t kTraceVersion = 1;        // a trace without tokens
constexpr uint32_t kTraceVersionTokens = 2;  // with the sample's name and each position's tokens

constexpr uint32_t kTraceSynthetic = 1u << 0;
constexpr uint32_t kTraceLookahead1 = 1u << 1;
constexpr uint32_t kTraceLookahead2 = 1u << 2;
constexpr uint32_t kTraceKnownFlags = kTraceSynthetic | kTraceLookahead1 | kTraceLookahead2;

constexpr uint32_t kMaxTraceLayers = 1024;
constexpr uint32_t kMaxTraceExperts = 65535;  // ids are u16
constexpr uint32_t kMaxTraceString = 4096;

enum class RecordKind : uint32_t {
    kPrefill = 0,
    kDecode = 1,
};

struct RouteTraceHeader {
    uint32_t flags = 0;
    uint32_t layers = 0;
    uint32_t experts = 0;
    uint32_t top_k = 0;
    uint32_t first_position = 0;
    std::string model_revision;   // the checkpoint revision the routes came from
    std::string workload;         // e.g. "chat", "code", "long-document", "synthetic"
    std::string source;           // what made the file: the converter and its inputs, or the generator's parameters
    std::string engine_revision;  // the capturing engine's revision; empty for a synthetic trace
    std::string engine_switches;  // the capture's engine settings, as given; empty for a synthetic trace
    std::string sample;           // version 2: the name of the prompt the sequence started from
    std::vector<float> bias;      // [layers][experts]

    bool synthetic() const { return (flags & kTraceSynthetic) != 0; }
    bool has_lookahead(uint32_t distance) const {
        return distance == 1 ? (flags & kTraceLookahead1) != 0 : distance == 2 ? (flags & kTraceLookahead2) != 0 : false;
    }
};

struct RouteTrace {
    RouteTraceHeader header;
    uint64_t prefill_records = 0;
    uint64_t decode_records = 0;
    std::vector<uint16_t> ids;         // [records][layers][top_k]
    std::vector<float> lookahead1;     // [records][layers][experts] with kTraceLookahead1, else empty
    std::vector<float> lookahead2;     // [records][layers][experts] with kTraceLookahead2, else empty
    // Version 2: the token of every record and the greedy token after it (-1: not computed).
    // Both empty in a version 1 trace.
    std::vector<int32_t> token_fed;
    std::vector<int32_t> token_chosen;

    uint32_t version() const { return token_fed.empty() ? kTraceVersion : kTraceVersionTokens; }

    uint64_t records() const { return prefill_records + decode_records; }
    uint64_t position(uint64_t record) const { return header.first_position + record; }
    RecordKind kind(uint64_t record) const { return record < prefill_records ? RecordKind::kPrefill : RecordKind::kDecode; }
    // The top_k ids of one record and layer, in rank order.
    const uint16_t *route(uint64_t record, uint32_t layer) const {
        return ids.data() + (record * header.layers + layer) * header.top_k;
    }
    // Layer layer + distance's scores on layer's input; distance is 1 or 2 and must be present.
    const float *lookahead(uint64_t record, uint32_t layer, uint32_t distance) const {
        const std::vector<float> &v = distance == 1 ? lookahead1 : lookahead2;
        return v.data() + (record * header.layers + layer) * header.experts;
    }
};

// Checks everything the file format promises: the shape limits, the strings, the vector sizes,
// every id below experts and distinct within its route, finite scores, and zero scores past the
// last layer. Tokens come for every record or for none, a fed token is not negative, and only a
// trace with tokens names a sample. On failure names the first offending record, layer and rank.
bool validate_route_trace(const RouteTrace &trace, std::string &error);

// Validates, then writes path through a temporary file renamed into place.
bool write_route_trace(const std::string &path, const RouteTrace &trace, std::string &error);

// Reads and validates path, of either version. Refuses a wrong magic, version or flag, a file whose size disagrees with
// its header, a record whose position or kind disagrees with its index, and a CRC mismatch.
bool read_route_trace(const std::string &path, RouteTrace &out, std::string &error);

// The trace up to its first decode_records decode records: the header, every prefill record and
// those decode records, with their tokens and look-ahead scores. A count at or past the trace's
// own returns a copy.
RouteTrace trace_head(const RouteTrace &trace, uint64_t decode_records);

// The n experts the look-ahead guess picks for layer + distance from record's scores on layer's
// input: the top n of score + bias, ties to the lower id, as the CUDA engine's top_k ranks them.
// Empty when the trace has no look-ahead at that distance, layer + distance is not below layers,
// or record is past the last one.
std::vector<uint32_t> lookahead_top(const RouteTrace &trace, uint64_t record, uint32_t layer, uint32_t distance, uint32_t n);

}  // namespace stbl::metal::cache
