#include "ds_engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int> parse_tokens(const std::string &s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

int main(int argc, char **argv) {
    std::string model_dir;
    std::string spv_dir = "build/shaders";
    std::string meta_dir = "../meta";
    std::string prompt_toks = "0";
    int max_tokens = 32;
    uint32_t ctx_len = 4096;
    double headroom_gib = 8.0;
    size_t max_slots = 0;
    int eos_id = 1;
    bool use_spec = false;
    int spec_fixed = 0;
    bool use_lookahead = true;
    int prefill_batch = 8;
    bool test_rollback = false;
    bool interactive = false;
    float temperature = 0.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string dump_state_path;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + flag);
            return argv[++i];
        };
        if (a == "--model") model_dir = need_val("--model");
        else if (a == "--spv" || a == "--spv-dir") spv_dir = need_val("--spv");
        else if (a == "--meta" || a == "--meta-dir") meta_dir = need_val("--meta");
        else if (a == "--tokens") prompt_toks = need_val("--tokens");
        else if (a == "--max-tokens") max_tokens = std::stoi(need_val("--max-tokens"));
        else if (a == "--ctx") ctx_len = (uint32_t)std::stoul(need_val("--ctx"));
        else if (a == "--headroom" || a == "--headroom-gib") headroom_gib = std::stod(need_val("--headroom"));
        else if (a == "--max-slots") max_slots = (size_t)std::stoull(need_val("--max-slots"));
        else if (a == "--eos") eos_id = std::stoi(need_val("--eos"));
        else if (a == "--spec") use_spec = true;
        else if (a == "--no-spec") use_spec = false;
        else if (a == "--spec-fixed") { use_spec = true; spec_fixed = std::stoi(need_val("--spec-fixed")); }
        else if (a == "--no-lookahead") use_lookahead = false;
        else if (a == "--lookahead") use_lookahead = true;
        else if (a == "--prefill-batch") prefill_batch = std::stoi(need_val("--prefill-batch"));
        else if (a == "--temp" || a == "--temperature") temperature = std::stof(need_val("--temp"));
        else if (a == "--top-k") top_k = std::stoi(need_val("--top-k"));
        else if (a == "--seed") seed = std::stoull(need_val("--seed"));
        else if (a == "--interactive") interactive = true;
        else if (a == "--test-rollback") test_rollback = true;
        else if (a == "--dump-state") dump_state_path = need_val("--dump-state");
        else if (a == "-h" || a == "--help") {
            std::cerr << "Usage: ds_cli --model DIR [--spv DIR] [--meta DIR] [--tokens 0,12,34]\n"
                      << "              [--max-tokens 32] [--ctx 4096] [--headroom 8.0] [--max-slots 0]\n"
                      << "              [--spec | --spec-fixed N | --no-spec] [--no-lookahead] [--prefill-batch 8]\n"
                      << "              [--temp 0.0] [--top-k 0] [--seed 42] [--interactive]\n";
            return 0;
        }
    }
    if (model_dir.empty()) {
        std::cerr << "Error: --model DIR is required\n";
        return 2;
    }

    try {
        auto t_load0 = std::chrono::steady_clock::now();
        stbl_vk::DsEngine eng;
        eng.open(model_dir, spv_dir, meta_dir, ctx_len, headroom_gib, max_slots, use_spec);
        eng.set_lookahead(use_lookahead);
        eng.set_sampling(temperature, top_k, seed);
        auto t_load1 = std::chrono::steady_clock::now();
        double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

        std::fprintf(stderr,
                     "stbl-vk: loaded in %.2f s | resident=%.2f GiB | expertCache=%zu slots (%.2f GiB across %zu <4GiB banks, hostImport=%d) | dspark=%s | lookahead=%s | temp=%.2f topK=%d\n",
                     load_s,
                     (double)eng.resident_bytes() / (1024.0 * 1024.0 * 1024.0),
                     eng.cache_slots(),
                     (double)eng.cache_bytes() / (1024.0 * 1024.0 * 1024.0),
                     eng.cache_banks(),
                     eng.cache_host_imported() ? 1 : 0,
                     eng.has_dspark() ? "ON" : "OFF",
                     eng.lookahead() ? "ON" : "OFF",
                     temperature, top_k);

        const int pb = std::max(1, std::min(prefill_batch, stbl_vk::kMaxPos));

        auto run_turn = [&](const std::vector<int> &prompt, int turn_idx) {
            eng.reset_stats();
            FILE *dump_f = nullptr;
            if (!dump_state_path.empty() && turn_idx == 0) {
                dump_f = std::fopen(dump_state_path.c_str(), "wb");
                if (!dump_f) throw std::runtime_error("Cannot open --dump-state file");
            }
            auto t_pf0 = std::chrono::steady_clock::now();
            int next_tok = 0;
            for (size_t i = 0; i < prompt.size();) {
                int cnt = (int)std::min<size_t>((size_t)pb, prompt.size() - i);
                bool is_last = (i + (size_t)cnt == prompt.size()) && (max_tokens > 0);
                eng.forward_batch(prompt.data() + i, cnt, is_last ? &next_tok : nullptr, false, is_last);
                if (dump_f) {
                    std::fwrite(eng.hidden_ptr(), sizeof(float), (size_t)cnt * eng.cfg().hc * eng.cfg().dim, dump_f);
                    std::fwrite(eng.pre_mix_ptr(), sizeof(float), (size_t)cnt * eng.cfg().hc, dump_f);
                }
                i += (size_t)cnt;
            }
            if (dump_f) std::fclose(dump_f);
            auto t_pf1 = std::chrono::steady_clock::now();
            double pf_s = std::chrono::duration<double>(t_pf1 - t_pf0).count();
            const auto pf_st = eng.stats();
            const auto pf_io = eng.io_stats();
            std::fprintf(stderr,
                         "stbl-vk: prefill %zu tok (batch=%d, ttft=%.0f ms) in %.2f s (%.2f tok/s) | hits=%llu misses=%llu ssdDem=%.2f GiB ssdPf=%.2f GiB ssdRaw=%.2f GiB (wait=%.2f ms lens=%.2f ms) gpu=%.2f ms | pf: sub=%llu hit=%llu (prom=%llu) cancel=%llu zc=%llu bounce=%llu\n",
                         prompt.size(), pb, pf_s * 1000.0, pf_s, (double)prompt.size() / std::max(pf_s, 1e-9),
                         (unsigned long long)pf_st.cache_hits, (unsigned long long)pf_st.cache_misses,
                         (double)pf_io.demand_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)pf_io.prefetch_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)pf_io.raw_cqe_bytes / (1024.0 * 1024.0 * 1024.0),
                         pf_st.ssd_ms, pf_st.lens_ms, pf_st.gpu_ms,
                         (unsigned long long)pf_st.prefetch_submitted,
                         (unsigned long long)pf_st.prefetch_hits,
                         (unsigned long long)pf_io.prefetch_jobs_hit,
                         (unsigned long long)pf_io.prefetch_jobs_cancelled,
                         (unsigned long long)pf_io.direct_zero_copy_pieces,
                         (unsigned long long)pf_io.direct_bounce_pieces);
            if (max_tokens <= 0) {
                std::cout << "TOKENS:" << std::endl;
                std::fflush(stderr);
                return;
            }

            // Decode loop
            eng.reset_stats();
            std::vector<int> generated;
            generated.push_back(next_tok);

            auto t_dec0 = std::chrono::steady_clock::now();
            while ((int)generated.size() < max_tokens && next_tok != eos_id) {
                if (use_spec && eng.has_dspark()) {
                    int rem = max_tokens - (int)generated.size();
                    std::vector<int> step_out;
                    next_tok = eng.spec_step(next_tok, step_out, rem, spec_fixed, eos_id);
                    for (int t : step_out) {
                        generated.push_back(t);
                        if (t == eos_id || (int)generated.size() >= max_tokens) {
                            next_tok = t;
                            break;
                        }
                    }
                } else {
                    next_tok = eng.forward_token(next_tok, true);
                    generated.push_back(next_tok);
                }
            }
            auto t_dec1 = std::chrono::steady_clock::now();
            double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
            const auto st = eng.stats();
            const auto iost = eng.io_stats();
            const int gen_steps = std::max(0, (int)generated.size() - 1);
            double hit_pct = (st.cache_hits + st.cache_misses) > 0
                                 ? 100.0 * (double)st.cache_hits / (double)(st.cache_hits + st.cache_misses)
                                 : 0.0;
            std::fprintf(stderr,
                         "stbl-vk: decode %d tok in %.2f s (%.2f tok/s) | cacheHit=%.2f%% (%llu/%llu) ssdDem=%.2f GiB ssdPf=%.2f GiB ssdRaw=%.2f GiB (wait=%.2f ms lens=%.2f ms) engram=%.2f ms gpu=%.2f ms",
                         gen_steps, dec_s, gen_steps > 0 ? (double)gen_steps / std::max(dec_s, 1e-9) : 0.0,
                         hit_pct, (unsigned long long)st.cache_hits, (unsigned long long)(st.cache_hits + st.cache_misses),
                         (double)iost.demand_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)iost.prefetch_bytes / (1024.0 * 1024.0 * 1024.0),
                         (double)iost.raw_cqe_bytes / (1024.0 * 1024.0 * 1024.0),
                         st.ssd_ms, st.lens_ms, st.engram_ms, st.gpu_ms);
            if (use_spec && eng.has_dspark()) {
                double acc_rate = st.spec_drafted > 0 ? 100.0 * (double)st.spec_accepted / (double)st.spec_drafted : 0.0;
                double tok_per_rd = st.spec_rounds > 0 ? (double)gen_steps / (double)st.spec_rounds : 0.0;
                std::fprintf(stderr,
                             " | dspark: rounds=%llu drafted=%llu accepted=%llu (%.1f%%, %.2f tok/rd) draft=%.2f ms mkHit=%llu/%llu",
                             (unsigned long long)st.spec_rounds, (unsigned long long)st.spec_drafted,
                             (unsigned long long)st.spec_accepted, acc_rate, tok_per_rd, st.draft_ms,
                             (unsigned long long)st.mk_cache_hits,
                             (unsigned long long)(st.mk_cache_hits + st.mk_cache_misses));
            }
            std::fprintf(stderr,
                         " | pf: sub=%llu hit=%llu (prom=%llu) cancel=%llu zc=%llu bounce=%llu\n",
                         (unsigned long long)st.prefetch_submitted,
                         (unsigned long long)st.prefetch_hits,
                         (unsigned long long)iost.prefetch_jobs_hit,
                         (unsigned long long)iost.prefetch_jobs_cancelled,
                         (unsigned long long)iost.direct_zero_copy_pieces,
                         (unsigned long long)iost.direct_bounce_pieces);
            double mib_per_tok = gen_steps > 0 ? ((double)iost.raw_cqe_bytes / (1024.0 * 1024.0)) / (double)gen_steps : 0.0;
            std::fprintf(stderr,
                         "stbl-vk: profile: mib/tok=%.1f | gpu(attn=%.1f moeHit=%.1f moeMiss=%.1f head=%.1f) ms | draftCache=%llu/%llu | ncol=[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu] | missCnt=[0:%llu,1:%llu,2:%llu,3:%llu,4:%llu,5:%llu,6:%llu,7+:%llu]\n",
                         mib_per_tok, st.attn_ms, st.moe_hit_ms, st.moe_miss_ms, st.head_ms,
                         (unsigned long long)st.draft_cache_hits,
                         (unsigned long long)(st.draft_cache_hits + st.draft_cache_misses),
                         (unsigned long long)st.ncol_hist[0], (unsigned long long)st.ncol_hist[1],
                         (unsigned long long)st.ncol_hist[2], (unsigned long long)st.ncol_hist[3],
                         (unsigned long long)st.ncol_hist[4], (unsigned long long)st.ncol_hist[5],
                         (unsigned long long)st.ncol_hist[6], (unsigned long long)st.ncol_hist[7],
                         (unsigned long long)st.miss_cnt_hist[0], (unsigned long long)st.miss_cnt_hist[1],
                         (unsigned long long)st.miss_cnt_hist[2], (unsigned long long)st.miss_cnt_hist[3],
                         (unsigned long long)st.miss_cnt_hist[4], (unsigned long long)st.miss_cnt_hist[5],
                         (unsigned long long)st.miss_cnt_hist[6], (unsigned long long)st.miss_cnt_hist[7]);
            std::fflush(stderr);

            std::cout << "TOKENS:";
            for (size_t i = 0; i < generated.size(); i++) {
                if (i) std::cout << ",";
                std::cout << generated[i];
            }
            std::cout << std::endl;
        };

        if (interactive) {
            std::string line;
            int turn_idx = 0;
            while (std::getline(std::cin, line)) {
                if (line == "EXIT" || line.empty()) break;
                if (line == "RESET") {
                    eng.reset_state();
                    continue;
                }
                if (line.rfind("PROMPT:", 0) == 0) {
                    std::vector<int> p = parse_tokens(line.substr(7));
                    if (!p.empty()) run_turn(p, turn_idx++);
                }
            }
            return 0;
        }

        std::vector<int> prompt = parse_tokens(prompt_toks);
        if (prompt.empty()) prompt.push_back(0);
        run_turn(prompt, 0);

        // Optional rollback correctness self-test: verify partial-accept (3/5 + rollback)
        // AND full-accept (3/3) match 1-token-at-a-time ground truth bit-for-bit!
        if (test_rollback && prompt.size() >= 2) {
            eng.reset_state();
            eng.set_sampling(0.0f, 0, seed);
            std::vector<int> seq = prompt;
            for (int t = 0; t < 4; t++) seq.push_back((prompt.back() + t + 1) % (int)eng.cfg().vocab);
            std::vector<int> ref_out;
            for (size_t i = 0; i < seq.size(); i++) {
                ref_out.push_back(eng.forward_token(seq[i], true));
            }

            // Batched with forced mismatch at offset 3 -> rollback to 3, then finish remaining
            eng.reset_state();
            for (size_t i = 0; i + 4 < seq.size(); i++) eng.forward_token(seq[i], false);
            size_t base = seq.size() - 4;
            int cand[5] = {seq[base], seq[base + 1], seq[base + 2], (seq[base + 3] + 7) % (int)eng.cfg().vocab, 0};
            int out_b[5] = {};
            eng.forward_batch(cand, 5, out_b, true, true);
            eng.rollback(3);  // keep only cand[0..2], undo cand[3..4]
            int out_last = eng.forward_token(seq[base + 3], true);

            if (out_b[0] != ref_out[base] || out_b[1] != ref_out[base + 1] ||
                out_b[2] != ref_out[base + 2] || out_last != ref_out[base + 3]) {
                std::fprintf(stderr, "ROLLBACK_TEST_FAILED: got [%d,%d,%d,%d] want [%d,%d,%d,%d]\n",
                             out_b[0], out_b[1], out_b[2], out_last,
                             ref_out[base], ref_out[base + 1], ref_out[base + 2], ref_out[base + 3]);
                return 3;
            }
            // Full-accept batch of 3
            eng.reset_state();
            for (size_t i = 0; i + 3 < seq.size(); i++) eng.forward_token(seq[i], false);
            int full_out[3] = {};
            eng.forward_batch(&seq[seq.size() - 3], 3, full_out, true, true);
            if (full_out[0] != ref_out[seq.size() - 3] || full_out[1] != ref_out[seq.size() - 2] ||
                full_out[2] != ref_out[seq.size() - 1]) {
                std::fprintf(stderr, "FULL_BATCH_TEST_FAILED\n");
                return 4;
            }
            std::fprintf(stderr, "stbl-vk: [PASS] partial-accept (3/5 + rollback) & full-accept (3/3) BIT-IDENTICAL to 1-tok ground truth!\n");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ds_cli ERROR: %s\n", e.what());
        return 1;
    }
}
