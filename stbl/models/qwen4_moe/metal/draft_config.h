#pragma once

#include <cstdlib>
#include <iomanip>
#include <sstream>

#include "models/qwen4_moe/metal/reference/mtp.h"

namespace stbl::models::qwen4_moe::metal {

// The price of a verify forward is fixed + positions * slope. The host
// reads BF16 matrices. The device can supply its own resident byte count
// and calibrated read rate without fitting to any benchmark prompt.
struct DraftBytes {
    double fixed = 0, slope = 0, step = 0;

    stbl::metal::engine::VerifyPrice price(double bytes_per_second) const {
        if (!(bytes_per_second > 0) || !std::isfinite(bytes_per_second))
            throw std::invalid_argument("bad draft bandwidth");
        return {fixed / bytes_per_second, slope / bytes_per_second, step / bytes_per_second};
    }
};

// head_bytes: of the whole output head as drafts read it, 0 for BF16.
// expert_bytes: of an expert as drafts read it, 0 for that of the main layers.
inline DraftBytes draft_bytes(const ModelShape &s, uint64_t slot_bytes, uint32_t rows, uint64_t head_bytes = 0,
                              uint64_t expert_bytes = 0) {
    if (!slot_bytes || !rows || rows > s.vocab) throw std::invalid_argument("bad draft cost dimensions");
    DraftBytes b;
    const auto bytes = [](const DecodeTensor &t) {
        double n = 2;
        for (auto d : t.shape) n *= d;
        return n;
    };
    // As qw_rule_defaults in qwen4_exp/load.cu prices a forward: its resident matrices without
    // the output head, which every position reads and the measured level accounts for.
    for (const auto &t : decode_tensors(s)) {
        if (t.name == "lm_head.weight") continue;
        if (t.kind == WeightKind::kResident || (t.kind == WeightKind::kRaw && t.shape.size() == 2)) b.fixed += bytes(t);
    }
    for (bool qsa : s.qsa) {
        if (!qsa) b.fixed += 2.0 * sizeof(float) * s.value_heads * s.linear_dim * s.linear_dim;
    }
    const double experts = double(s.top_k) * slot_bytes;
    b.slope = s.qsa.size() * experts;
    const double row = head_bytes ? double(head_bytes) / s.vocab : 2.0 * s.hidden;
    b.step = (expert_bytes ? double(s.top_k) * expert_bytes : experts) + 2.0 * s.hidden + row * rows;
    for (const auto &t : mtp_tensors(s)) if (t.kind != WeightKind::kExpert) b.step += bytes(t);
    return b;
}

inline int draft_option(const char *name, int fallback, int lo = 0, int hi = 1) {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    if (v[1] || v[0] < '0' + lo || v[0] > '0' + hi) throw std::invalid_argument(std::string("invalid ") + name);
    return v[0] - '0';
}

inline reference::MtpConfig draft_config(double step_seconds) {
    reference::MtpConfig cfg;
    cfg.drafts = draft_option("STBL_MTP_DRAFTS", 7, 1, 7);
    cfg.norm_per_stream = draft_option("STBL_QW_MTP_HNORM", 0);
    cfg.limit_rows = draft_option("STBL_QW_DRAFT_ROWS", 1);
    cfg.rule.dynamic = draft_option("STBL_CONF_DYN_VER", 1, 0, 2);
    cfg.rule.margin = draft_option("STBL_CONF_MARGIN", 1);
    cfg.rule.calibrate = draft_option("STBL_DRAFT_CAL", 1);
    cfg.rule.retry = draft_option("STBL_DRAFT_RETRY", 0);
    cfg.rule.step_seconds = step_seconds;
    if (const char *v = std::getenv("STBL_QW_CAL_PRIOR"); v && *v) {
        std::istringstream in(v);
        char comma;
        if (!(in >> cfg.rule.intercept >> comma >> cfg.rule.slope) || comma != ',' || !in.eof())
            throw std::invalid_argument("invalid STBL_QW_CAL_PRIOR");
    }
    for (auto key : {"STBL_QW_CAL", "STBL_QW_MTP_FP8", "STBL_QW_HEAD_PIPE", "STBL_QW_LEAF", "STBL_QW_DRAFT_SPECIAL"})
        if (draft_option(key, 0)) throw std::invalid_argument(std::string(key) + " unavailable for BF16 drafts");
    return cfg;
}

// run.py reads these with libc.getenv after open. Leave user values (even
// empty strings) alone and release our defaults when the model closes.
class DraftEnvironment {
public:
    DraftEnvironment() = default;
    DraftEnvironment(const DraftEnvironment &) = delete;
    DraftEnvironment &operator=(const DraftEnvironment &) = delete;
    ~DraftEnvironment() {
        for (const auto &[key, value] : owned_) {
            const char *v = std::getenv(key);
            if (v && value == v) unsetenv(key);
        }
    }
    void publish(const stbl::metal::engine::VerifyPrice &p) {
        std::ostringstream prior;
        prior << std::setprecision(17) << p.fixed << ',' << p.slope;
        keep("STBL_VPRIOR_AS", prior.str());
        keep("STBL_VPRIOR_SCALE", "1");
        keep("STBL_VCOST_CARRY", "1");
        keep("STBL_DRAFT_CAL", "1");
    }

private:
    void keep(const char *key, const std::string &value) {
        if (std::getenv(key)) return;
        if (setenv(key, value.c_str(), 0)) throw std::runtime_error(std::string("cannot set ") + key);
        owned_.emplace_back(key, value);
    }
    std::vector<std::pair<const char *, std::string>> owned_;
};

}  // namespace stbl::models::qwen4_moe::metal
