#pragma once

// A forward acquires a union per layer. Drafts add a variable number of
// single-layer acquisitions between forwards, which do not fit the fixed
// [position][layer][rank] shape of RouteTrace. Record the actual order.
#include <cstdint>
#include <istream>
#include <list>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stbl::metal::cache {

class DraftReplay {
public:
    struct Counts {
        uint64_t hits = 0, misses = 0;
    } main, mtp;

    explicit DraftReplay(uint32_t capacity) : capacity_(capacity) {
        if (!capacity) throw std::invalid_argument("zero cache capacity");
    }
    DraftReplay(const DraftReplay &) = delete;
    DraftReplay &operator=(const DraftReplay &) = delete;

    void acquire(uint32_t group, uint32_t layer, const std::vector<uint32_t> &ids) {
        if (group > 1 || (group && layer) || layer == UINT32_MAX || ids.empty() || ids.size() > capacity_ ||
            std::unordered_set<uint32_t>(ids.begin(), ids.end()).size() != ids.size())
            throw std::invalid_argument("invalid draft trace acquisition");
        auto &stats = group ? mtp : main;
        const uint64_t base = uint64_t{group ? UINT32_MAX : layer} << 32;
        // Protect hits before admitting misses, then leave all slots in rank order.
        for (auto id : ids) {
            auto it = where_.find(base | id);
            if (it != where_.end()) lru_.splice(lru_.begin(), lru_, it->second);
        }
        for (auto id : ids) {
            const auto key = base | id;
            auto it = where_.find(key);
            if (it != where_.end()) {
                ++stats.hits;
                lru_.splice(lru_.begin(), lru_, it->second);
            } else {
                ++stats.misses;
                if (lru_.size() == capacity_) {
                    where_.erase(lru_.back());
                    lru_.pop_back();
                }
                lru_.push_front(key);
                where_[key] = lru_.begin();
            }
        }
    }

    static void record(std::ostream &out, uint32_t group, uint32_t layer, const std::vector<uint32_t> &ids) {
        out << (group ? "mtp " : "main ") << layer;
        for (auto id : ids) out << ' ' << id;
        out << '\n';
    }

    // The last line. A trace that was cut short has none, or one that counts other rows.
    static void finish(std::ostream &out, uint64_t rows) { out << "end " << rows << '\n'; }

    void read(std::istream &in) {
        std::string line, tag, extra;
        int64_t layers, experts;
        if (!std::getline(in, line)) throw std::runtime_error("missing draft trace");
        std::istringstream header(line);
        if (!(header >> tag >> layers >> experts) || tag != "STBLDRAFT1" || layers < 1 || layers > UINT32_MAX ||
            experts < 1 || experts > UINT32_MAX || header >> extra) throw std::runtime_error("bad draft trace header");
        int64_t count = 0;
        bool ended = false;
        while (!ended && std::getline(in, line)) {
            std::istringstream row(line);
            int64_t layer, id;
            if (line.compare(0, 4, "end ") == 0) {
                int64_t rows;
                if (!(row >> tag >> rows) || row >> extra || rows != count)
                    throw std::runtime_error("the draft trace ends with '" + line + "' after " + std::to_string(count) + " rows");
                if (std::getline(in, line)) throw std::runtime_error("the draft trace goes on after its end line");
                ended = true;
                continue;
            }
            if (!(row >> tag >> layer) || (tag != "main" && tag != "mtp") || layer < 0 || layer >= layers)
                throw std::runtime_error("bad draft trace group or layer");
            std::vector<uint32_t> ids;
            while (row >> std::ws && !row.eof()) {
                if (!(row >> id) || id < 0 || id >= experts) throw std::runtime_error("bad expert in draft trace");
                ids.push_back(static_cast<uint32_t>(id));
            }
            acquire(tag == "mtp", layer, ids);
            ++count;
        }
        if (!ended) {
            throw std::runtime_error("incomplete draft trace: no end line after " + std::to_string(count) +
                                     " rows. Capture it again; to a trace from before the end line that is known to be whole, append 'end " +
                                     std::to_string(count) + "'");
        }
        if (!count) throw std::runtime_error("the draft trace has no rows");
    }

private:
    uint32_t capacity_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> where_;
};

}  // namespace stbl::metal::cache
