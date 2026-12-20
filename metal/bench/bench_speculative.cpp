// End-to-end greedy target versus causal one-token MTP. The two runs start
// with separate empty expert caches. Only the test mode injects proposals.
#include <chrono>
#include <filesystem>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "host_env.h"
#include "metal/compute/benchmark_lock.h"
#include "models/qwen4_moe/metal/f11_policy.h"
#include "models/qwen4_moe/metal/mtp.h"
#include "models/qwen4_moe/metal/speculative.h"

namespace {
using namespace stbl::models::qwen4_moe::metal;
using namespace stbl::metal::compute;
using namespace stbl::metal::compute::report;
using namespace stbl::metal::compute::selection;
namespace weights = stbl::metal::weights;
using Clock = std::chrono::steady_clock;
constexpr uint32_t steps = 96;
constexpr uint32_t capacity = 2048;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

void check(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

// Chat.encode_ids in chat mode. The story is the existing 43-token prompt.
// The code prompt is code-py-1 from scripts/prompts_train.json.
std::vector<int32_t> prompt(const std::string &name) {
    std::vector<int32_t> ids{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198};
    if (name == "story")
        ids.insert(ids.end(), {7734, 264, 2716, 3255, 883, 264, 324, 55965, 51624, 852, 13325, 264, 1876, 303,
                               264, 16002, 494, 279, 3725, 13});
    else if (name == "code")
        ids.insert(ids.end(), {7734, 264, 12654, 5148, 421, 14159, 3299, 32655, 303, 264, 1414, 999, 321, 22741,
                               279, 1844, 220, 17, 15, 13});
    else if (name == "science")
        ids.insert(ids.end(), {4199, 1503, 264, 46026, 1304, 30, 79091, 424, 364, 264, 21520, 5600, 4514, 6086, 13});
    else throw std::runtime_error("unknown prompt");
    ids.insert(ids.end(), {248046, 198, 248045, 74455, 198, 248068, 248069});
    return ids;
}

struct Model {
    std::unique_ptr<Dispatcher> disp;
    std::unique_ptr<weights::WeightStore> store;
    std::unique_ptr<ExpertStream> stream;
    std::unique_ptr<Qwen4Decoder> decoder;
    std::unique_ptr<PairVerifier> pair;
    std::unique_ptr<MtpDraft> draft;
    double setup = 0;

    Model(char **args, bool speculate, bool test) {
        const auto start = Clock::now();
        const std::string ckpt = args[5];
        ComputeError err;
        weights::Error we;
        std::string why;
        if (!Dispatcher::create(args[1], "", disp, err) || !load_decode_libraries(*disp, args[2], args[3], err) ||
            (speculate && !disp->load_library(kSpecLibrary, args[4], err))) throw std::runtime_error(err.format());
        if (!weights::WeightStore::open(ckpt, {ckpt + ".f11", ckpt + ".f11res"}, weights::qwen4_moe_production_spec(), store, we))
            throw std::runtime_error(we.format());
        DecodeWeights staged;
        if (!stage_decode_weights(*disp, *store, staged, err)) throw std::runtime_error(err.format());
        ExpertStreamConfig stream_config;
        stream_config.capacity = test ? 64 : capacity;
        stream_config.sample_store = false;  // stage_decode_weights verified the same store.
        check(ExpertStream::open(*disp, *store, stream_config, stream, why), why);
        MoeSublayerRequest probe;
        probe.shape = kQwen4MoeSublayerShape;
        F11Policy::selected(*disp).bind(probe);
        check(probe.gate_up_variant.decode == F11DecodeKind::kDec4Words &&
              probe.down_variant.decode == F11DecodeKind::kDec4Bytes, "GD not qualified");
        Qwen4DecoderConfig cfg;
        cfg.context = 256;
        cfg.gate_up_variant = probe.gate_up_variant;
        cfg.down_variant = probe.down_variant;
        check(Qwen4Decoder::open(*disp, *store, *stream, std::move(staged), cfg, decoder, why), why);
        if (speculate) {
            pair = std::make_unique<PairVerifier>(*decoder);
            draft = std::make_unique<MtpDraft>();
            check(pair->open(why), why);
            check(draft->open(*decoder, ckpt, why), why);
        }
        setup = elapsed(start);
    }
};

const uint16_t *hidden(const Qwen4Decoder &d) {
    return static_cast<const uint16_t *>(d.work().contents()) + d.layout().final_h / 2;
}

void boundaries(Model &model) {
    auto &d = *model.decoder;
    auto &pair = *model.pair;
    std::string why;
    PairResult result;
    check(!pair.verify(-1, 0, result, why) && !pair.verify(0, d.shape().vocab, result, why) && d.position() == 0,
          "bad pair changed the sequence");
    check(!model.draft->append(1, hidden(d), 0, nullptr, why) && !model.draft->append(0, nullptr, 0, nullptr, why) &&
          !model.draft->append(0, hidden(d), -1, nullptr, why) && model.draft->position() == 0, "bad draft advanced");
    DecodeRound round;
    check(!greedy_round(d, nullptr, nullptr, 0, 2, round, why) && end_token(248044) && end_token(248046),
          "missing prompt or EOS");
    constexpr size_t n = 24;
    std::vector<int32_t> tokens{248045};
    std::vector<std::vector<uint16_t>> logits, streams;
    const size_t v = d.shape().vocab, words = d.shape().streams * d.shape().hidden;
    DecodeTokenReport time;
    for (unsigned i = 0; i < n; ++i) {
        int32_t next;
        check(d.step(tokens.back(), next, time, why), why);
        tokens.push_back(next);
        logits.emplace_back(d.logits(), d.logits() + v);
        streams.emplace_back(hidden(d), hidden(d) + words);
    }
    const auto exact = [&](size_t p, const uint16_t *log, const uint16_t *h) {
        check(!std::memcmp(log, logits[p].data(), v * 2) && !std::memcmp(h, streams[p].data(), words * 2),
              "logits or hidden streams differ at " + std::to_string(p));
    };
    // Shift the accept/reject pattern across pooling, GDN and PLE ring boundaries.
    for (unsigned phase = 0; phase < 2; ++phase) {
        d.restart();
        while (d.position() < n) {
            const size_t p = d.position();
            if (p + 1 == n || (p && p % 7 == 0)) {
                int32_t next;
                check(d.step(tokens[p], next, time, why), why);
                exact(p, d.logits(), hidden(d));
                continue;
            }
            const bool accept = (p + phase) % 3 == 0 && !end_token(tokens[p + 1]);
            const int32_t proposal = accept ? tokens[p + 1] : (tokens[p + 1] + 1) % v;
            check(pair.verify(tokens[p], proposal, result, why), why);
            check(result.accepted == accept && result.first == tokens[p + 1] && result.next == tokens[p + 1 + accept] &&
                  d.position() == p + 1 + accept && result.time.batches == 41, "wrong prefix or position");
            exact(p, pair.first_logits(), pair.first_hidden());
            exact(d.position() - 1, d.logits(), hidden(d));
        }
    }
    d.restart();
    int32_t next;
    check(d.step(tokens[0], next, time, why), why);
    check(!greedy_round(d, &pair, nullptr, next, 1, round, why) &&
          !greedy_round(d, &pair, model.draft.get(), next, 0, round, why) &&
          !greedy_round(d, &pair, model.draft.get(), 248046, 2, round, why) && d.position() == 1, "invalid round");
    check(greedy_round(d, &pair, model.draft.get(), next, 1, round, why), why);
    check(round.proposal == -1 && !round.accepted && d.position() == 2, "tail crossed the budget");
    exact(1, d.logits(), hidden(d));
    std::cout << "PASS forced matches, rejections, tail, invalid tokens, restart and continuation, 48 positions\n";
}

struct Trace {
    std::vector<uint16_t> logits;
    std::vector<int32_t> tokens;
    std::vector<DecodeRound> rounds;
    double prefill = 0;
    uint64_t reads = 0, misses = 0, lookups = 0;
    void record(const uint16_t *words, uint32_t vocab, int32_t token) {
        logits.insert(logits.end(), words, words + vocab);
        tokens.push_back(token);
    }
};

void generate(Model &m, const std::vector<int32_t> &ids, uint32_t budget, Trace &trace, const std::function<void()> &sample) {
    auto &d = *m.decoder;
    const auto vocab = d.shape().vocab;
    trace.logits.reserve((ids.size() + budget) * vocab);
    d.restart();
    if (m.draft) m.draft->restart();
    int32_t anchor = -1;
    std::string why;
    for (size_t i = 0; i < ids.size(); ++i) {
        DecodeTokenReport t;
        const auto start = Clock::now();
        check(d.step(ids[i], anchor, t, why), why);
        if (m.draft && i + 1 < ids.size()) check(m.draft->append(i, hidden(d), ids[i + 1], nullptr, why), why);
        trace.prefill += elapsed(start);
        trace.record(d.logits(), vocab, anchor);
    }
    sample();
    const auto before = m.stream->cache().stats();
    uint32_t left = budget;
    while (left && !end_token(anchor)) {
        DecodeRound r;
        check(greedy_round(d, m.pair.get(), m.draft.get(), anchor, left, r, why), why);
        trace.record(r.accepted ? m.pair->first_logits() : d.logits(), vocab, r.first);
        if (r.accepted) trace.record(d.logits(), vocab, r.next);
        left -= 1 + r.accepted;
        check(d.position() == ids.size() + budget - left, "incorrect committed prefix");
        trace.rounds.push_back(r);
        anchor = r.next;
    }
    const auto after = m.stream->cache().stats();
    trace.reads = after.read_bytes - before.read_bytes;
    trace.misses = after.demand_misses - before.demand_misses;
    trace.lookups = after.lookups - before.lookups;
    check(!after.failed_loads && !after.quarantined_slots && !d.row_stats().failed, "stream or row failure");
    sample();
}

void print_trace(std::ostream &js, const Trace &t, bool spec, double setup) {
    js << std::setprecision(12) << "{\"mode\":\"" << (spec ? "mtp" : "serial") << "\",\"setup_us\":" << setup
       << ",\"prefill_us\":" << t.prefill << ",\"read_bytes\":" << t.reads << ",\"misses\":" << t.misses
       << ",\"lookups\":" << t.lookups << ",\"rounds\":[";
    for (const auto &r : t.rounds) {
        js << (&r == t.rounds.data() ? "" : ",") << "\n{\"anchor\":" << r.anchor << ",\"proposal\":" << r.proposal
           << ",\"first\":" << r.first << ",\"next\":" << r.next << ",\"accepted\":" << (r.accepted ? "true" : "false")
           << ",\"wall_us\":" << r.wall_us << ",\"draft_us\":" << r.draft_us << ",\"gpu_us\":" << r.target.gpu_us
           << ",\"wait_us\":" << r.target.read_wait_us << ",\"batches\":" << r.target.batches << "}";
    }
    js << "]}";
}

bool measure(char **args, const std::string &order, const std::string &name, const std::string &output) {
    check(order == "ab" || order == "ba", "order must be ab or ba");
    const auto ids = prompt(name);
    RunHeader header;
    header.kind = "greedy_mtp_pair";
    header.run_id = make_fresh_run_id();
    header.started_utc = utc_now_iso();
    header.repo_revision = STBL_SPEC_REVISION;
    auto env = capture_host_environment_start();
    std::vector<MemorySample> memory;
    const auto sample = [&]() {
        memory.emplace_back();
        check(sample_memory(memory.back()), "memory sampling failed");
    };
    sample();
    Trace traces[2];
    std::ostringstream paths;
    std::string shaders, device;
    for (unsigned i = 0; i < 2; ++i) {
        const bool spec = order[i] == 'b';
        Model model(args, spec, false);
        sample();
        header.checkpoint = model.store->catalog().revision;
        if (spec) {
            const auto &d = *model.disp;
            device = d.device_caps().name;
            shaders = json_escape(d.compiler_settings().kernel_sha256);
            for (const char *key : {kDenseLibrary, kQwen4Library, kSpecLibrary})
                shaders += "," + json_escape(d.library_sha256(key));
        }
        generate(model, ids, steps, traces[i], sample);
        if (i) paths << ",\n";
        print_trace(paths, traces[i], spec, model.setup);
        std::cerr << name << " " << (spec ? "mtp" : "serial") << " rounds " << traces[i].rounds.size()
                  << " positions " << traces[i].tokens.size() << "\n";
    }
    check(traces[0].tokens == traces[1].tokens && traces[0].logits == traces[1].logits, "serial and MTP logits differ");
    sample();
    capture_host_environment_end(env);
    bool valid = env.power_source == "ac_power" && env.has_low_power_mode && !env.low_power_mode &&
                 env.thermal_state_start == "nominal" && env.thermal_state_end == "nominal";
    for (const auto &s : memory) if (memory_pressure(memory.front(), s)) valid = false;
    std::ostringstream js;
    js << header_json(header, valid) << "\"decoder_revision\":" << json_escape(STBL_DECODER_REVISION)
       << ",\"device\":" << json_escape(device) << ",\"shaders\":[" << shaders
       << "],\"host\":" << host_environment_json(env) << ",\"memory\":[";
    for (const auto &s : memory)
        js << (&s == memory.data() ? "" : ",") << "{\"swapins\":" << s.swapins << ",\"swapouts\":" << s.swapouts
           << ",\"pressure\":" << s.pressure << ",\"device_bytes\":" << s.device_bytes
           << ",\"recommended_bytes\":" << s.recommended_bytes << "}";
    js << "],\"case\":" << json_escape(name) << ",\"order\":" << json_escape(order) << ",\"capacity\":" << capacity
       << ",\"prompt\":" << ids.size() << ",\"budget\":" << steps << ",\"compared_words\":" << traces[0].logits.size()
       << ",\"paths\":[" << paths.str() << "]}\n";
    check(atomic_write_text(output, js.str()), "report write");
    if (!valid) std::cerr << "Rejected for swap, pressure, device budget, power or thermal state\n";
    return valid;
}

int run(int argc, char **args) {
    const bool test = argc == 7 && std::string(args[6]) == "test";
    const bool sweep = argc == 8 && std::string(args[6]) == "sweep";
    check(test || sweep || argc == 9, "expected shaders, checkpoint, then test, sweep directory or order case report");
    using Lock = stbl::metal::BenchmarkLock;
    Lock lock;
    if (!lock.acquire(test ? Lock::Use::Checkpoint : Lock::Use::Measurement)) return 75;
    if (test) {
        Model m(args, true, true);
        boundaries(m);
        Trace spec, serial;
        const std::vector<int32_t> ids{248045, 8678, 198, 24342, 286};
        generate(m, ids, 12, spec, [] {});
        m.pair.reset();
        m.draft.reset();
        generate(m, ids, 12, serial, [] {});
        check(spec.tokens == serial.tokens && spec.logits == serial.logits, "causal MTP parity");
        std::cout << "PASS causal MTP parity, " << serial.logits.size() << " logit words\n";
        return 0;
    }
    if (!sweep) return measure(args, args[6], args[7], args[8]) ? 0 : 1;

    // Keep one exclusive lock for the sweep. Open and destroy both models
    // inside every independently guarded pair, even after a rejected run.
    namespace fs = std::filesystem;
    const fs::path dir(args[7]);
    check(fs::create_directories(dir), "sweep requires a new output directory");
    const std::string cases[] = {"story", "code", "science"};
    bool ok = true;
    for (const std::string order : {"ab", "ba"}) {
        for (unsigned i = 0; i < 3; ++i) {
            const auto &name = cases[order == "ab" ? i : 2 - i];
            const auto file = dir / (order + "-" + name + ".json");
            const bool passed = measure(args, order, name, file.string());
            std::cerr << file.filename() << (passed ? " passed" : " rejected") << "\n";
            ok = passed && ok;
        }
    }
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "bench_speculative: " << e.what() << "\n";
        return 1;
    }
}
