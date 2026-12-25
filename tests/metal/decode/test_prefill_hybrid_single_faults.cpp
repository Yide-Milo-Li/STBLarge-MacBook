// Use the real C entry points and the decoder's existing hooks in one
// fixture executable. No test symbols or fault switches in the library.
#include "metal/engine/stbl_api.cpp"

#include <iostream>
#include <tuple>

namespace {

void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

void option(const char *name, const char *value) {
    check(!setenv(name, value, 1), name);
}

std::vector<uint8_t> save(stbl_model *m) {
    std::vector<uint8_t> image(stbl_state_size(m));
    check(!image.empty() && stbl_state_save(m, image.data(), image.size()) == int64_t(image.size()), stbl_error(m));
    return image;
}

auto result(stbl_model *m, const int *ids, int n) {
    std::vector<float> logits(m->vocab);
    const int token = stbl_prefill(m, ids, n, logits.data());
    check(token >= 0 && stbl_pos(m) == n, stbl_error(m));
    std::vector<uint8_t> bits(logits.size() * sizeof(float));
    memcpy(bits.data(), logits.data(), bits.size());
    return std::make_tuple(token, std::move(bits), save(m));
}

void recovery(stbl_model *m, const int *ids) {
    constexpr int n = 18, cut = 9;
    option("STBL_METAL_PREFILL_HYBRID_TAIL", "9");
    const auto image = save(m);
    auto &d = *m->decoder;
    auto &cache = m->stream->cache();
    std::vector<uint64_t> starts;
    d.set_commit_hook([&](uint64_t pos, auto, auto, const auto &) {
        if (starts.empty() || starts.back() != pos) starts.push_back(pos);
    });
    const auto expected = result(m, ids, n);
    d.set_commit_hook({});
    check(starts == std::vector<uint64_t>{0, cut, cut + 8} && m->span_capacity == cut,
          "expected a layer prefix, one full chunk and one step");
    const auto restore = [&] { check(!stbl_state_load(m, image.data(), image.size()), stbl_error(m)); };
    const auto fail = [&](int position, const char *reason) {
        std::vector<float> logits(m->vocab, -42.0f);
        check(stbl_prefill(m, ids, n, logits.data()) < 0 && strstr(stbl_error(m), reason), "missing injected failure");
        check(stbl_pos(m) == position && !m->prefill_spans && !m->span_capacity && !m->span_bytes &&
              logits == std::vector<float>(m->vocab, -42.0f), "partial result escaped");
        check(stbl_rollback(m, n - 1) < 0 && !stbl_state_size(m) && stbl_step(m, 0, nullptr) < 0 &&
              stbl_prefill(m, ids, n, nullptr) < 0 && stbl_pos(m) == position, "failed decoder continued");
    };
    // The last injection follows one successful eight-row suffix tile.
    for (int at : {0, cut, cut + 8}) {
        restore();
        int fired = 0;
        d.set_commit_hook([&](uint64_t pos, auto, auto, const auto &) {
            if (pos == uint64_t(at) && ++fired == 1) throw std::runtime_error("injected commit");
        });
        fail(at, "injected commit");
        d.set_commit_hook({});
        check(fired == 1, "retried a partial prompt");
        cache.drain();
        for (uint32_t i = 0; i < m->stream->config().capacity; ++i) {
            const auto slot = cache.slot(i);
            check(!slot.pins && !slot.holds && !slot.waiters, "failed prefill retained a lease");
        }
        restore();
        check(result(m, ids, n) == expected, "restore changed prefill after fault");
    }
    std::cout << "PASS prefix and suffix faults, lease release and restore" << std::endl;

    restore();
    bool exposed = false;
    d.set_commit_hook([&](uint64_t pos, auto, auto, const auto &) { exposed = pos == cut; });
    d.set_wait_fault([&](auto, auto) { return !exposed; });
    fail(cut, "completion was not reported");
    check(cache.stats().quarantined_slots && stbl_state_load(m, image.data(), image.size()) < 0 &&
          strstr(stbl_error(m), "not reported"), "uncertain suffix allowed restore");
    stbl_reset(m);
    check(stbl_step(m, 0, nullptr) < 0, "uncertain suffix allowed reset");
    std::cout << "PASS lost suffix completion requires reopen" << std::endl;
}

void projection(stbl_model *m, const int *ids) {
    constexpr int n = 66, cut = n - 1;
    auto &d = *m->decoder;
    auto *weights = static_cast<uint16_t *>(d.tensor("lm_head.weight")->contents());
    const auto run = [&] {
        stbl_reset(m);
        return result(m, ids, n);
    };
    option("STBL_METAL_LAYER_PREFILL", "0");
    const auto expected = run();
    option("STBL_METAL_LAYER_PREFILL", "1");
    option("STBL_METAL_PREFILL_HYBRID_TAIL", "1");
    // Only the CPU test device advertises these synthetic capabilities,
    // after open and kernel selection. This exercises the guard, not Metal.
    auto &caps = const_cast<DeviceCapabilities &>(m->disp->device_caps());
    auto &settings = const_cast<CompilerSettings &>(m->disp->compiler_settings());
    check(caps.name == "mock-cpu", "expected CPU dispatcher");
    caps.name = "Apple M5 Pro";
    settings.math_mode = "MTLMathModeSafe";
    settings.math_floating_point_functions = "MTLMathFloatingPointFunctionsPrecise";
    for (bool outlier : {false, true}) {
        // An unused logit stays poisoned until the first suffix submission.
        // Raise only the cut's normalized input to the bound in the second run.
        auto *first = const_cast<uint16_t *>(d.logits());
        *first = 0x7fc0;
        bool injected = false, checked = false;
        d.set_wait_fault([&](uint64_t pos, uint32_t layer) {
            if (outlier && !injected && pos == cut - 1 && layer == d.shape().qsa.size()) {
                auto *work = static_cast<uint8_t *>(d.work().contents());
                *reinterpret_cast<uint16_t *>(work + d.layout().final_site.x) = 0x4f80;
                injected = true;
            }
            return true;
        });
        d.set_commit_hook([&](uint64_t pos, auto, auto, const auto &) {
            if (pos != cut || checked) return;
            check((*first != 0x7fc0) == outlier, "wrong projection at the cut");
            checked = true;
        });
        check(run() == expected && injected == outlier && checked, "range guard changed output or MTP state");
        d.set_wait_fault({});
        d.set_commit_hook({});
    }
    stbl_reset(m);
    weights[0] = 0x7fc0;
    check(stbl_prefill(m, ids, n, nullptr) < 0 && strstr(stbl_error(m), "nonfinite prompt logit") &&
          !stbl_pos(m) && !m->prefill_spans, "unbounded head bypassed the prefix logit scan");
    std::fill_n(weights, size_t{d.shape().vocab} * d.shape().hidden, 0);
    stbl_reset(m);
    check(stbl_prefill(m, ids, 10, nullptr) == 0, "tie did not choose the first token");
    std::cout << "PASS simulated bounded skip, input outlier, nonfinite refusal and greedy tie" << std::endl;
}

}  // namespace

int main(int argc, char **argv) try {
    check(argc == 2, "expected converted fixture directory");
    option("STBL_METAL_ANY_SHAPE", "1");
    option("STBL_DSPARK", "1");
    option("STBL_METAL_LAYER_PREFILL", "1");
    option("STBL_METAL_PREFILL_HYBRID_TAIL", "0");
    int ids[66];
    for (int i = 0; i < 66; ++i) ids[i] = (7 * i + 1) % 128;
    for (auto test : {recovery, projection}) {
        char err[2048] = {};
        std::unique_ptr<stbl_model, decltype(&stbl_close)> model(stbl_open(argv[1], 66, 80, err, sizeof err), stbl_close);
        check(model && model->vocab == 128 && model->disp->device_caps().name == "mock-cpu", err);
        test(model.get(), ids);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
