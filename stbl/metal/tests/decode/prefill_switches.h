#pragma once

// The switches that let a layer-wise prefill overlap its work, and every combination of them for the failure tests.
// Include it from one source file of a test program only.

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

constexpr const char *kOverlapSwitches[] = {"STBL_METAL_PREFILL_DENSE_AHEAD", "STBL_METAL_PREFILL_EXPERTS_AHEAD",
                                            "STBL_METAL_PREFILL_READS_AHEAD"};
constexpr unsigned kDense = 1, kExperts = 2, kReads = 4, kCombinations = 8;  // bits of a combination

inline void select_overlap(unsigned combination) {
    for (unsigned i = 0; i < 3; ++i)
        if (setenv(kOverlapSwitches[i], combination >> i & 1 ? "1" : "0", 1)) throw std::runtime_error("setting a switch");
}

inline std::string overlap_name(unsigned combination) {
    std::string name;
    for (unsigned i = 0; i < 3; ++i)
        if (combination >> i & 1) name += std::string(name.empty() ? "" : "+") + (i == 0 ? "dense" : i == 1 ? "experts" : "reads");
    return name.empty() ? "no overlap" : name;
}

// All combinations, or those that STBL_TEST_OVERLAP lists as digits, such as 07. A slow simulator can share them out.
inline std::vector<unsigned> overlap_combinations() {
    const char *chosen = std::getenv("STBL_TEST_OVERLAP");
    std::vector<unsigned> all;
    for (const char *c = chosen && *chosen ? chosen : "01234567"; *c; ++c) {
        if (*c < '0' || *c >= char('0' + kCombinations)) throw std::runtime_error("STBL_TEST_OVERLAP takes digits from 0 to 7");
        all.push_back(*c - '0');
    }
    return all;
}
