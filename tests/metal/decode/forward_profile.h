#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "metal/cache/json_string.h"
#include "models/qwen4_moe/metal/forward_profile.h"

namespace forward_profile {

using namespace stbl::models::qwen4_moe::metal;
using stbl::metal::cache::quote;

inline std::ostream &operator<<(std::ostream &out, const ForwardProfile::Stage &s) {
    return out << "{\"encode_us\":" << s.encode_us << ",\"dispatches\":" << s.dispatches << "}";
}

// Write each block after its clocks have stopped. A partial file has no
// closing pass record and cannot pass the offline coverage checks.
class Capture {
    struct Close {
        void operator()(FILE *f) const { std::fclose(f); }
    };
    std::unique_ptr<FILE, Close> file_;
    std::ostringstream out_;

    void emit() {
        const auto line = out_.str() + "\n";
        if (std::fwrite(line.data(), 1, line.size(), file_.get()) != line.size())
            throw std::runtime_error("cannot write forward profile");
        out_.str("");
    }

public:
    explicit Capture(const std::string &path) : file_(std::fopen(path.c_str(), "wx")) {
        if (!file_) throw std::runtime_error("cannot create new forward profile " + path);
        out_ << std::setprecision(17) << std::boolalpha;
    }

    template<class Args, class Hash, class RouteCount>
    void run(const Args &args, Qwen4Decoder &d, ExpertStream &stream, ForwardProfile &profile,
             const std::vector<int64_t> &ids, size_t tokens, const std::string &pair, const std::string &device,
             uint64_t model, const std::string &f11_columns, Hash hash, RouteCount route_count) {
        const auto &s = d.shape();
        const bool mock = args.mock || args.any_shape || device == "mock-cpu";
        out_ << "{\"kind\":\"run\",\"version\":1,\"mock\":" << mock << ",\"device\":" << quote(device)
             << ",\"model\":\"" << std::hex << model << std::dec << "\",\"pair\":" << quote(pair)
             << ",\"capacity\":" << args.capacity << ",\"readers\":" << args.readers << ",\"context\":" << args.context
             << ",\"preload\":" << args.preload << ",\"top_k\":" << s.top_k << ",\"experts\":" << s.experts
             << ",\"vocab\":" << s.vocab << ",\"layers\":" << s.qsa.size() << ",\"ple_layer\":" << s.ple_layer
             << ",\"f11_columns\":" << quote(f11_columns)
             << ",\"tokens\":" << tokens << ",\"passes\":" << args.passes << ",\"forward\":" << args.forward << "}";
        emit();
        const uint32_t width = args.forward ? args.forward : 1;
        std::vector<std::pair<int32_t, uint64_t>> baseline(tokens);
        std::string error;
        for (size_t pass = 0; pass < args.passes; ++pass) {
            if (pass) d.restart();
            for (size_t pos = 0; pos < tokens; pos += width) {
                const uint32_t n = static_cast<uint32_t>(std::min<size_t>(width, tokens - pos));
                const auto cache = stream.cache().stats();
                const auto rows = d.row_stats();
                DecodeTokenReport r;
                int32_t next[kForwardWidth];
                if (!(args.forward ? d.forward(ids.data() + pos, n, next, r, error) : d.step(ids[pos], next[0], r, error)))
                    throw std::runtime_error(error);
                const auto after = stream.cache().stats();
                const auto read = d.row_stats();
                if (r.position != pos || d.position() != pos + n || r.rebuilt_batches || r.head_skipped ||
                    r.batches != profile.submits.size() || r.batches != r.batch_times.size() ||
                    after.failed_loads != cache.failed_loads || rows.failed != read.failed ||
                    r.demand_misses != after.demand_misses - cache.demand_misses || r.hits != after.hits - cache.hits ||
                    r.prefetch_hits || (args.preload && r.demand_misses))
                    throw std::runtime_error("inconsistent forward profile report");
                out_ << "{\"kind\":\"block\",\"pass\":" << pass + 1 << ",\"pos\":" << pos << ",\"width\":" << n
                     << ",\"wall_us\":" << r.wall_us << ",\"head_us\":" << r.head_us << ",\"encode_us\":" << r.encode_us
                     << ",\"slot_wait_us\":" << r.read_wait_us << ",\"row_wait_us\":" << r.row_wait_us
                     << ",\"select_us\":" << r.select_us << ",\"lookup_us\":" << r.lookup_us
                     << ",\"dispatches\":" << r.dispatches << ",\"head\":" << profile.head << ",\"fold\":" << profile.fold
                     << ",\"cache\":{\"hits\":" << r.hits << ",\"misses\":" << r.demand_misses << ",\"late\":" << r.late_hits
                     << ",\"evictions\":" << after.evictions - cache.evictions << ",\"read_bytes\":" << after.read_bytes - cache.read_bytes
                     << ",\"read_ns\":" << after.read_ns - cache.read_ns << ",\"crc_ns\":" << after.crc_ns - cache.crc_ns
                     << ",\"bind_ns\":" << after.bind_ns - cache.bind_ns << ",\"row_bytes\":" << read.read_bytes - rows.read_bytes
                     << ",\"row_read_ns\":" << read.read_ns - rows.read_ns << "},\"layers\":[";
                for (uint32_t i = 0; i < s.qsa.size(); ++i) {
                    const auto &l = profile.layers[i];
                    out_ << (i ? "," : "") << "{\"layer\":" << i << ",\"body\":\"" << (s.qsa[i] ? "qsa" : "gdn")
                         << "\",\"entry\":" << l.entry << ",\"ple\":" << l.ple << ",\"attention\":" << l.attention
                         << ",\"exit\":" << l.exit << ",\"router_shared\":" << l.router_shared << ",\"routed\":" << l.routed
                         << ",\"route_us\":" << l.select_us << ",\"qsa_select_us\":" << l.qsa_select_us
                         << ",\"lookup_us\":" << l.lookup_us << ",\"slot_wait_us\":" << l.slot_wait_us
                         << ",\"row_wait_us\":" << l.row_wait_us << ",\"ready_us\":" << l.ready_us
                         << ",\"hits\":" << l.hits << ",\"misses\":" << l.misses << ",\"late\":" << l.late
                         << ",\"pairs\":" << n * s.top_k << ",\"unique\":" << route_count(d, i, n) << "}";
                }
                out_ << "],\"submits\":[";
                for (size_t i = 0; i < r.batches; ++i) {
                    const auto &b = r.batch_times[i];
                    const auto &t = profile.submits[i];
                    out_ << (i ? "," : "") << "{\"layer\":" << b.layer << ",\"part\":" << unsigned(b.part)
                         << ",\"dispatches\":" << t.dispatches << ",\"encode_us\":" << b.encode_us
                         << ",\"commit_us\":" << t.commit_us << ",\"wait_us\":" << t.wait_us << ",\"done_us\":" << b.done_us;
                    // The CPU dispatcher supplies synthetic device times.
                    if (mock) out_ << ",\"gpu_us\":null,\"batch_us\":null";
                    else {
                        if (!std::isfinite(b.gpu_us) || !std::isfinite(b.wall_us) || b.gpu_us <= 0 || b.wall_us <= 0)
                            throw std::runtime_error("missing Metal command buffer timing");
                        out_ << ",\"gpu_us\":" << b.gpu_us << ",\"batch_us\":" << b.wall_us;
                    }
                    out_ << "}";
                }
                out_ << "],\"rows\":[";
                for (uint32_t j = 0; j < n; ++j) {
                    const auto bits = hash(d.logits() + size_t{j} * s.vocab, size_t{s.vocab} * 2);
                    const auto row = std::make_pair(next[j], bits);
                    if (pass && row != baseline[pos + j]) throw std::runtime_error("forward profile differs after restart");
                    baseline[pos + j] = row;
                    out_ << (j ? "," : "") << "[" << ids[pos + j] << "," << next[j] << ",\"" << std::hex << bits << std::dec << "\"]";
                }
                out_ << "]}";
                emit();
            }
            // The last retained forward has no successor to fold it.
            const auto start = ForwardProfile::Clock::now();
            if (args.forward && !d.commit(error)) throw std::runtime_error(error);
            const double us = std::chrono::duration<double, std::micro>(ForwardProfile::Clock::now() - start).count();
            if (d.history().size() != tokens || !std::equal(d.history().begin(), d.history().end(), ids.begin()))
                throw std::runtime_error("forward profile final history differs");
            out_ << "{\"kind\":\"end\",\"pass\":" << pass + 1 << ",\"final_commit_us\":" << (args.forward ? us : 0) << "}";
            emit();
        }
        if (std::fclose(file_.release())) throw std::runtime_error("cannot close forward profile");
    }
};

}  // namespace forward_profile
