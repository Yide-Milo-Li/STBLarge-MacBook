// trace_tool: makes and inspects route traces (route_trace.h).
//
//   trace_tool convert --log FILE --out FILE --prompt-tokens N --model-revision REV --workload TAG
//                      --engine-revision REV [--engine-switches TEXT] [--shape L,E,K]
//   trace_tool synth   --out FILE [--shape L,E,K] [--prefill N] [--decode N] [--zipf S] [--reuse P] [--seed N]
//                      [--lookahead P]
//   trace_tool stats   --trace FILE [--json FILE]
//   trace_tool check   --trace FILE
//
// Exit status: 0 done, 1 refused (the message names why), 2 bad usage.

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <vector>

#include "guess_log.h"
#include "route_trace.h"
#include "synth_trace.h"
#include "trace_stats.h"

using namespace stbl::metal::cache;

namespace {

int usage(const std::string &why) {
    fprintf(stderr, "trace_tool: %s\n", why.c_str());
    fprintf(stderr,
            "usage:\n"
            "  trace_tool convert --log FILE --out FILE --prompt-tokens N --model-revision REV --workload TAG\n"
            "                     --engine-revision REV [--engine-switches TEXT] [--shape L,E,K]\n"
            "  trace_tool synth   --out FILE [--shape L,E,K] [--prefill N] [--decode N] [--zipf S] [--reuse P] [--seed N]\n"
            "                     [--lookahead P]\n"
            "  trace_tool stats   --trace FILE [--json FILE]\n"
            "  trace_tool check   --trace FILE\n");
    return 2;
}

int refuse(const char *command, const std::string &why) {
    fprintf(stderr, "trace_tool %s: %s\n", command, why.c_str());
    return 1;
}

bool parse_u64(const std::string &s, uint64_t &v) {
    if (s.empty() || s[0] < '0' || s[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    v = strtoull(s.c_str(), &end, 10);
    return errno == 0 && *end == '\0';
}

bool parse_u32(const std::string &s, uint32_t &v) {
    uint64_t w = 0;
    if (!parse_u64(s, w) || w > UINT32_MAX) return false;
    v = static_cast<uint32_t>(w);
    return true;
}

bool parse_double(const std::string &s, double &v) {
    if (s.empty()) return false;
    errno = 0;
    char *end = nullptr;
    v = strtod(s.c_str(), &end);
    return errno == 0 && *end == '\0';
}

bool parse_shape(const std::string &s, uint32_t &layers, uint32_t &experts, uint32_t &top_k) {
    const size_t a = s.find(','), b = a == std::string::npos ? a : s.find(',', a + 1);
    if (b == std::string::npos) return false;
    return parse_u32(s.substr(0, a), layers) && parse_u32(s.substr(a + 1, b - a - 1), experts) && parse_u32(s.substr(b + 1), top_k);
}

// --name value pairs; false (with why) on a stray word, a missing value, a repeat or a name not allowed.
bool parse_options(int argc, char **argv, const std::vector<std::string> &allowed, std::map<std::string, std::string> &out,
                   std::string &why) {
    for (int i = 2; i < argc; i += 2) {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0) {
            why = "unexpected argument " + name;
            return false;
        }
        bool known = false;
        for (const auto &a : allowed) known = known || a == name.substr(2);
        if (!known) {
            why = "unknown option " + name;
            return false;
        }
        if (i + 1 >= argc) {
            why = name + " needs a value";
            return false;
        }
        if (!out.emplace(name.substr(2), argv[i + 1]).second) {
            why = name + " is given twice";
            return false;
        }
    }
    return true;
}

bool write_text(const std::string &path, const std::string &text, std::string &error) {
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        error = "cannot create " + path + ": " + strerror(errno);
        return false;
    }
    const bool ok = fwrite(text.data(), 1, text.size(), f) == text.size();
    if (fclose(f) != 0 || !ok) {
        error = "cannot write " + path;
        return false;
    }
    return true;
}

void print_summary(const RouteTrace &t) {
    const RouteTraceHeader &h = t.header;
    const bool l1 = h.has_lookahead(1), l2 = h.has_lookahead(2);
    const char *lookahead = l1 && l2 ? "L+1 and L+2" : l1 ? "L+1" : l2 ? "L+2" : "none";
    printf("%s trace: layers %u, experts %u, top_k %u; positions %u..%llu (%llu prefill, %llu decode); look-ahead %s\n",
           h.synthetic() ? "synthetic" : "captured", h.layers, h.experts, h.top_k, h.first_position,
           static_cast<unsigned long long>(t.position(t.records() - 1)), static_cast<unsigned long long>(t.prefill_records),
           static_cast<unsigned long long>(t.decode_records), lookahead);
    printf("model %s; workload %s; source %s\n", h.model_revision.c_str(), h.workload.c_str(), h.source.c_str());
    // A trace without tokens prints as it always did.
    if (t.version() == kTraceVersionTokens) printf("sample %s; the token of every position and the one chosen after it\n", h.sample.c_str());
}

int run_convert(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"log", "out", "prompt-tokens", "model-revision", "workload", "engine-revision", "engine-switches", "shape"},
                       o, why))
        return usage(why);
    for (const char *need : {"log", "out", "prompt-tokens", "model-revision", "workload", "engine-revision"})
        if (o[need].empty()) return usage(std::string("convert needs --") + need);
    GuessLogOptions g;
    if (!parse_u64(o["prompt-tokens"], g.prompt_tokens)) return usage("--prompt-tokens takes a whole number");
    if (o.count("shape") && !parse_shape(o["shape"], g.layers, g.experts, g.top_k)) return usage("--shape takes L,E,K");
    g.model_revision = o["model-revision"];
    g.workload = o["workload"];
    g.engine_revision = o["engine-revision"];
    g.engine_switches = o["engine-switches"];
    RouteTrace t;
    std::string error;
    if (!convert_guess_log(o["log"], g, t, error)) return refuse("convert", error);
    if (!write_route_trace(o["out"], t, error)) return refuse("convert", error);
    print_summary(t);
    return 0;
}

int run_synth(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"out", "shape", "prefill", "decode", "zipf", "reuse", "seed", "lookahead"}, o, why)) {
        return usage(why);
    }
    if (o["out"].empty()) return usage("synth needs --out");
    SynthOptions s;
    if (o.count("shape") && !parse_shape(o["shape"], s.layers, s.experts, s.top_k)) return usage("--shape takes L,E,K");
    if (o.count("prefill") && !parse_u64(o["prefill"], s.prefill_tokens)) return usage("--prefill takes a whole number");
    if (o.count("decode") && !parse_u64(o["decode"], s.decode_tokens)) return usage("--decode takes a whole number");
    if (o.count("zipf") && !parse_double(o["zipf"], s.zipf_s)) return usage("--zipf takes a number");
    if (o.count("reuse") && !parse_double(o["reuse"], s.reuse)) return usage("--reuse takes a number");
    if (o.count("seed") && !parse_u64(o["seed"], s.seed)) return usage("--seed takes a whole number");
    if (o.count("lookahead") && !parse_double(o["lookahead"], s.lookahead)) return usage("--lookahead takes a number");
    RouteTrace t;
    std::string error;
    if (!make_synthetic_trace(s, t, error)) return refuse("synth", error);
    if (!write_route_trace(o["out"], t, error)) return refuse("synth", error);
    print_summary(t);
    return 0;
}

int run_stats(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"trace", "json"}, o, why)) return usage(why);
    if (o["trace"].empty()) return usage("stats needs --trace");
    RouteTrace t;
    std::string error;
    if (!read_route_trace(o["trace"], t, error)) return refuse("stats", error);
    const std::string json = trace_stats_json(t, compute_trace_stats(t));
    if (o.count("json")) {
        if (!write_text(o["json"], json, error)) return refuse("stats", error);
        print_summary(t);
    } else {
        fputs(json.c_str(), stdout);
    }
    return 0;
}

int run_check(int argc, char **argv) {
    std::map<std::string, std::string> o;
    std::string why;
    if (!parse_options(argc, argv, {"trace"}, o, why)) return usage(why);
    if (o["trace"].empty()) return usage("check needs --trace");
    RouteTrace t;
    std::string error;
    if (!read_route_trace(o["trace"], t, error)) return refuse("check", error);
    print_summary(t);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) return usage("no command");
    const std::string command = argv[1];
    if (command == "convert") return run_convert(argc, argv);
    if (command == "synth") return run_synth(argc, argv);
    if (command == "stats") return run_stats(argc, argv);
    if (command == "check") return run_check(argc, argv);
    return usage("unknown command " + command);
}
