#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace stbl::metal::engine {

using std::exp;
#include "core/draft_cal.h"

// All prices are seconds. The verifier's intercept can be negative after
// fitting, so do not clamp it or reinterpret the caller's fit as milliseconds.
struct VerifyPrice {
    double fixed, slope, draft;
};

struct RuleConfig {
    int dynamic = 1;  // 0: caller's block cost, 1: time/token, 2: recent rate
    bool margin = true, calibrate = true;
    double intercept = -0.8429, slope = 0.4208;  // core/drafter.h, DraftCalib
    double step_seconds = 0;
    bool retry = false;  // offer one draft after a long run of rounds without any
};

// The serial, no-leaf branch of core/spec.cu. The caller measures the work
// so the same rule can also replay a round with injected costs.
class DraftRule {
public:
    using Saved = std::array<double, 5 + DraftCal::kWords>;
    // A retry that fails may cost 1/50 of the time of the rounds without a draft before it. Each
    // failure in a row halves that, twice at most.
    static constexpr double kRetryRounds = 50;
    static constexpr unsigned kRetryDoublings = 2;

    explicit DraftRule(RuleConfig c = {}) : config_(c) {
        if (c.dynamic < 0 || c.dynamic > 2 || !std::isfinite(c.intercept) || !std::isfinite(c.slope) ||
            !std::isfinite(c.step_seconds) || c.step_seconds < 0) throw std::invalid_argument("invalid draft rule");
        reset();
    }

    void reset() {
        cal_.start(config_.intercept, config_.slope);
        fixed_ = 0;
        first_ = later_ = config_.step_seconds;
        rate_tokens_ = 3.2;
        rate_seconds_ = 0.22;
        streak_ = {};
    }

    struct Round {
        VerifyPrice price;
        double overhead, best, reach = 1, tokens = 1;
        unsigned count = 0;
        bool retry = false;  // the first draft is offered whatever its price
        bool last = false;   // no draft may follow an accepted one
    };

    Round start(VerifyPrice price, double flush_seconds) {
        if (!std::isfinite(price.fixed) || !std::isfinite(price.slope) || !std::isfinite(price.draft))
            throw std::invalid_argument("invalid verify price");
        price.draft = std::max(0.0, price.draft);  // negative after the caller's wall clock was set back
        update(fixed_, flush_seconds);
        Round r{price, std::max(0.0, first_ - later_), 0};
        r.best = cost(r, 0, 1);
        // The gate assumes a margin of 4 and can stay shut although the text gives larger ones. Where it
        // does, the round after a retry that paid offers its first draft at any margin and more by theirs.
        const bool paid = std::exchange(streak_.paid, false);
        r.last = config_.retry && streak_.rounds >= retry_after(r);
        r.retry = r.last || (paid && !try_first(r));
        streak_.alone = r.retry ? round_seconds(r, 0) : 0;
        ++streak_.rounds;
        ++streak_.missed;
        return r;
    }

    // Before reading the first head, try the recipe's optimistic margin.
    bool try_first(const Round &r) const {
        return r.retry || !config_.margin || cost(r, 1, 1 + probability(4.0)) < r.best;
    }

    void observe(unsigned k, double seconds) {
        update(k ? later_ : first_, seconds);
        // Nothing updates these averages while the gate is shut. The step of a retry stands in for
        // every round they missed. A single draft is priced at the dearer one, so both change.
        const unsigned missed = std::exchange(streak_.missed, 0u);
        for (unsigned n = 1; streak_.alone && n < missed; ++n) {
            update(first_, seconds);
            if (later_ > seconds) update(later_, seconds);
        }
    }

    bool worth(Round &r, double margin, double seconds) {
        if (config_.margin) observe(r.count, seconds);
        const double reach = r.reach * probability(margin);
        const double next = cost(r, r.count + 1, r.tokens + reach);
        const bool refused = !(next < r.best);
        if (refused && (!r.retry || r.count)) return false;
        if (!r.count) {
            r.last = r.last || refused;
            // A retry counts as failed until finish() finds that it paid. A block that the caller
            // changed never gets there.
            streak_.failed = r.retry ? std::min(streak_.failed + 1, kRetryDoublings) : 0;
            streak_.rounds = 0;
        }
        r.reach = reach;
        r.tokens += reach;
        r.best = next;
        ++r.count;
        return true;
    }

    // Whether a verified round of `drafts` can keep `keep` positions, the
    // anchor included, when its first `matched` drafts were right. Fewer than
    // matched + 1 is a cut (token cap, end or stop token, thinking budget).
    static bool consistent(size_t drafts, size_t keep, size_t matched) {
        return matched <= drafts && keep <= matched + 1;
    }

    // Labels are conditional on all earlier drafts matching. Never train on
    // hypothetical positions past the first rejection. A cut keeps fewer tokens
    // than the verify confirmed, so the labels follow `matched` and the rate
    // follows `keep`. Without `matched` the round is taken as not cut.
    void finish(const std::vector<float> &margins, size_t keep, double elapsed,
                std::optional<size_t> matched = {}) {
        const size_t right = matched.value_or(keep ? keep - 1 : 0);
        if (!consistent(margins.size(), keep, right) || !std::isfinite(elapsed) || elapsed < 0)
            throw std::invalid_argument("invalid draft verdict");
        if (config_.calibrate && config_.margin && keep && !margins.empty()) {
            for (size_t i = 0; i < std::min(right + 1, margins.size()); ++i) {
                // Bound the bin conversion in DraftCal even for extreme BF16 logits.
                const double v = margins[i];
                if (v >= 0 && v < 1e9) cal_.add(v, i < right);
            }
            cal_.fit();
        }
        // Faster per token than rounds without drafts?
        if (keep && right && elapsed < (right + 1) * streak_.alone) {
            streak_.paid = true;
            streak_.failed = 0;
        }
        rate_tokens_ = 0.97 * rate_tokens_ + keep;
        rate_seconds_ = 0.97 * rate_seconds_ + elapsed;
    }

    Saved save() const {
        Saved v{fixed_, first_, later_, rate_tokens_, rate_seconds_};
        cal_.save(v.data() + 5);
        return v;
    }

    void load(const Saved &v) {
        for (double x : v) if (!std::isfinite(x)) throw std::runtime_error("nonfinite draft state");
        if (v[0] < 0 || v[1] < 0 || v[2] < 0 || v[3] < 0 || v[4] <= 0)
            throw std::runtime_error("invalid draft costs");
        DraftCal candidate = cal_;
        candidate.load(v.data() + 5);
        double labels = 0;
        for (int b = 0; b < DraftCal::kBins; ++b) {
            if (candidate.right[b] < 0 || candidate.right[b] > candidate.total[b] || candidate.msum[b] < 0)
                throw std::runtime_error("invalid draft bin");
            labels += candidate.total[b];
        }
        if (labels != candidate.labels) throw std::runtime_error("invalid draft label count");
        fixed_ = v[0];
        first_ = v[1];
        later_ = v[2];
        rate_tokens_ = v[3];
        rate_seconds_ = v[4];
        cal_ = candidate;
        streak_ = {};
    }

    double probability(double margin) const {
        // Qwen's drafter always returns confidence zero. The logit gap is
        // the input to the margin fit, not the confidence sent to Python.
        const double logit = config_.margin ? cal_.w1 + cal_.w2 * margin : -0.1;
        return 1.0 / (1.0 + std::exp(-logit));
    }

private:
    static void update(double &avg, double seconds) {
        if (!std::isfinite(seconds) || seconds < 0) throw std::invalid_argument("invalid draft time");
        avg = 0.9 * avg + 0.1 * seconds;
    }

    double round_seconds(const Round &r, unsigned n) const {
        const double draft = config_.dynamic ? fixed_ + (n ? r.overhead + n * later_ : 0) : r.price.draft;
        return draft + r.price.fixed + (n + 1) * r.price.slope;
    }

    double cost(const Round &r, unsigned n, double tokens) const {
        const double total = round_seconds(r, n);
        return config_.dynamic == 2 ? rate_tokens_ / rate_seconds_ * total - tokens : total / tokens;
    }

    // How many rounds without a draft pay for the next retry. One that fails costs a step and one
    // more verified position. `share` relates that to a round without drafts.
    double retry_after(const Round &r) const {
        const double share = (std::max(first_, later_) + r.price.slope) / round_seconds(r, 0);
        // A right draft saves one round. A price above that is either stale, and must not stretch
        // the wait, or true, and the longer waits after a failure limit it.
        return std::ceil(kRetryRounds * (share > 0 && share < 1 ? share : 1)) * (1u << streak_.failed);
    }

    // Not saved with a session: a loaded or new sequence starts a new streak.
    struct Streak {
        unsigned rounds = 0;  // without an offer
        unsigned failed = 0;  // doublings of the wait
        unsigned missed = 0;  // without a measured step, this round included
        double alone = 0;     // in a retry, the seconds of a round without drafts
        bool paid = false;    // the last round was a retry that paid
    };

    RuleConfig config_;
    DraftCal cal_;
    Streak streak_;
    double fixed_, first_, later_, rate_tokens_, rate_seconds_;
};

}  // namespace stbl::metal::engine
