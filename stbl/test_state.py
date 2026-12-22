"""What a saved state holds (core/state.cu) on the host: no GPU, no engine library, no model. A C++ driver takes core/state_list.h, the
session functions of core/state.cu and stbl_reset of core/engine_api.cu as they are, with the device copies as memcpy, and runs them on
state lists of every recipe's shape (window rings, compressor slots, appended rows of one and of four positions, recurrent states and
their convolution rings, a draft head whose newest row waits for the next token), filled as the recipes fill them: a prefill, rounds
of drafts verified and rolled back, single steps. Per shape and length:
  - fresh: a long sequence, stbl_reset, a short one, saved: byte for byte the state of an engine that saw the short one only;
  - rows: the saved copy is the buffers where the sequence wrote and zeros where it did not, nothing else changed; the buffers
    themselves are as before the save;
  - load: a state loaded over another sequence and continued ends with the uninterrupted sequence's main rows; a draft head's rows
    may differ only where it could not write them.
Counter-examples: core/state.cu with one kind of row left out of the zeroing, each caught.
usage: python3 stbl/test_state.py   (exit 0 when all hold; c++ builds the driver: CXX overrides it)"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CXX = os.environ.get("CXX", "c++")

DRIVER = r'''
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

typedef int cudaStream_t;
enum { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };
#define CK(x) (void)(x)
int cudaMemcpyAsync(void *d, const void *s, size_t n, int, cudaStream_t) { return memcpy(d, s, n), 0; }
int cudaStreamSynchronize(cudaStream_t) { return 0; }
constexpr int kMaxPos = 8;

struct stbl_model;
struct PfState {
    int64_t hand_end = -1;
};
#include "core/state_list.h"
struct Drafter {
    virtual ~Drafter() = default;
    virtual void flush(stbl_model *) {}
    virtual void sync(stbl_model *) {}
    UNWRITTEN  // core/drafter.h's own line
};
struct Recipe {
    std::string n;
    const char *name() const { return n.c_str(); }
    void state_fold(stbl_model *) {}
};
struct stbl_model {
    struct { int vocab = 1000, experts = 16, layers = 2; } c;
    StateList state;
    Recipe *recipe = nullptr;
    std::unique_ptr<Drafter> drafter;
    PfState *lwp = nullptr;
    cudaStream_t st = 0;
    int pos = 0, ctx = 0, batch_pos0 = 0, batch_n = 0, rec_pend = 0, ext_nv = 0, top1_n = -1, ev_long_from = 0;
    int64_t ev_off = 0;
    uint64_t seq_epoch = 0;
    size_t undo_used = 0;
    std::vector<int> undo;
    bool ext_next = false, round_open = false, seq_bad = false;
};
size_t rule_words(const stbl_model *) { return 2; }
void rule_save(const stbl_model *, double *w) { w[0] = 1, w[1] = 2; }
void rule_load(stbl_model *, const double *) {}
void rule_reset(stbl_model *) {}
void ev_long_set(stbl_model *, bool) {}
bool late_back(stbl_model *) { return true; }

STATE_CU
RESET_CU

// Position p of sequence `tag` in a row's float i (never 0, another tag's never the same)
float val(int tag, int entry, int p, int i) { return (float)(tag * 1000003 + entry * 10007 + p * 17 + i) + 0.5f; }
constexpr int kNever = INT_MAX / 2;  // a row no kept position of this sequence wrote

struct Shape {
    const char *name;
    int window, ratio, conv, hist, head;  // rows of the window ring (0: none), positions a group, convolution ring rows, a host history;
};                                        // head: 0 none, 1 window rings written by flush, 2 / 3 / 4 a carry (4: saved with the state)

struct Sim;
struct Head : Drafter {
    Sim *s;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1;
    bool carry_done = false;
    explicit Head(Sim *s) : s(s) {}
    void flush(stbl_model *m) override;
    void sync(stbl_model *m) override;
    int unwritten() const override { return carry_done ? -1 : carry_pos; }
    void next(stbl_model *m, int p0, int n);
};

struct Sim {
    Shape sh;
    stbl_model m;
    Recipe r;
    std::vector<std::vector<float>> buf;
    std::vector<std::vector<int>> at;  // per entry and row: the position whose rows it holds (this sequence's), else kNever
    std::vector<int64_t> hist;
    int tag = 1, L;  // L: the head's first entry
    Head *head = nullptr;

    void add(StateKind k, int layer, size_t row, int rows, int per = 1) {
        buf.emplace_back(row * rows, 0.f), at.emplace_back(rows, kNever);
        StateEntry e{k, layer, nullptr, row, rows, per};
        m.state.e.push_back(e);
    }
    Sim(const Shape &s, int ctx) : sh(s) {
        r.n = s.name, m.recipe = &r, m.ctx = ctx;
        for (int il = 0; il < 2; il++) {
            if (s.window) add(StateKind::kRing, il, 3, s.window);
            add(StateKind::kAppend, il, 5, ctx);
            if (s.ratio > 1) add(StateKind::kAppend, il, 4, ctx / s.ratio + 1, s.ratio), add(StateKind::kSlot, il, 3, s.ratio);
            if (s.conv) add(StateKind::kRecurrent, il, 6, 4), add(StateKind::kRing, il, 3, s.conv);
        }
        m.state.recurrent = s.conv != 0;
        L = (int)m.state.e.size();
        if (s.head == 1) add(StateKind::kRing, 2, 3, s.window), add(StateKind::kRing, 2, 7, 1);
        if (s.head >= 2) add(StateKind::kAppend, 2, 5, ctx), add(StateKind::kAppend, 2, 4, ctx / 4 + 1, 4);
        if (s.head == 3) add(StateKind::kRing, 2, 2, 11);
        if (s.head == 4) add(StateKind::kSlot, 2, 8, 1);
        for (size_t i = 0; i < buf.size(); i++) m.state.e[i].p = buf[i].data();
        if (s.hist) m.state.hist = &hist;
        if (s.head) m.drafter.reset(head = new Head(this));
    }
    void put(int i, int row, int p, int salt = 0, int holds = -1) {
        StateEntry &e = m.state.e[i];
        for (size_t k = 0; k < e.row; k++) e.p[row * e.row + k] = val(tag + salt, i, p, (int)k);
        at[i][row] = holds < 0 ? p : holds;
    }
    // entries a .. b - 1 at position p, as a forward's kernels write them (an appended group when p completes it)
    void rows(int a, int b, int p, int salt = 0, int holds = -1) {
        for (int i = a; i < b; i++) {
            const StateEntry &e = m.state.e[i];
            if (e.kind == StateKind::kRecurrent) {
                for (int r = 0; r < e.rows && !salt; r++) put(i, r, p);
            } else if (e.kind == StateKind::kAppend) {
                if ((p + 1) % e.per == 0) put(i, p / e.per, p, salt, holds);
            } else if (!(i >= L && sh.head == 4 && e.kind == StateKind::kSlot)) {
                put(i, p % e.rows, p, salt, holds);
            }
        }
    }
    // n positions of which `keep` stay: the dropped ones wrote their rows too (salt); prefill: the draft head follows at once
    void forward(int n, int keep) {
        head ? head->flush(&m) : void();
        const int p0 = m.pos;
        if (p0 == 0 && sh.conv)  // (the recipe's begin)
            for (int i = 0; i < L; i++) {
                const StateEntry &e = m.state.e[i];
                if (e.kind == StateKind::kRecurrent || (e.kind == StateKind::kRing && e.rows == sh.conv)) std::fill(buf[i].begin(), buf[i].end(), 0.f);
            }
        for (int j = 0; j < n; j++) rows(0, L, p0 + j, j < keep ? 0 : 500, j < keep ? -1 : kNever);
        // a window ring's rows go back at a rollback; a wrapped row then holds the position a ring's length before again
        for (int i = 0; i < L; i++) {
            const StateEntry &e = m.state.e[i];
            if (e.kind != StateKind::kRing && e.kind != StateKind::kSlot) continue;
            for (int j = keep; j < n; j++)
                if (const int q = p0 + j - e.rows; q >= 0 && q < p0 + keep && (q + e.rows >= p0 + keep)) put(i, q % e.rows, q);
        }
        if (sh.hist)
            for (int j = 0; j < keep; j++) hist.push_back(tag * 1000 + p0 + j);
        m.batch_pos0 = p0, m.batch_n = keep, m.pos = p0 + keep;
        if (head) head->pend_p0 = p0, head->pend_n = keep;
    }
    // a draft round's first step writes the carry's rows, the later ones scratch rows after it
    void draft(int k) {
        if (sh.head < 2 || m.pos == 0) return;
        head->flush(&m);
        if (head->carry_pos != m.pos - 1) return;
        rows(L, (int)buf.size(), head->carry_pos), head->carry_done = true;
        for (int j = 1; j < k && head->carry_pos + j < m.ctx; j++) put(L, head->carry_pos + j, head->carry_pos + j, 500, kNever);
    }
    void reset(int t) {
        stbl_reset(&m), tag = t;
        for (auto &a : at) std::fill(a.begin(), a.end(), kNever);
    }
    // n more positions: way 0 one prefill, 1 single steps, 2 rounds of drafts (some dropped), the last round's drafts dropped too
    void feed(int n, int way) {
        for (int left = n, k = 0; left > 0; k++) {
            const int keep = way == 0 ? std::min(left, 64) : way == 1 ? 1 : std::min(left, 1 + k % 5);
            const int width = way == 2 ? std::min(8, std::min(keep + 1 + k % 3, m.ctx - m.pos)) : keep;
            if (way == 2) draft(1 + k % 4);
            forward(width, keep), left -= keep;
        }
    }
    std::vector<uint8_t> save() {
        std::vector<uint8_t> b(state_size(&m, m.pos), 0xa5);
        if (state_save(&m, b.data(), b.size()) != b.size()) throw std::runtime_error("size");
        return b;
    }
};

void Head::next(stbl_model *m, int p0, int n) {  // rows of p0 .. p0 + n - 2 (their next tokens known), the last one the carry
    if (carry_pos >= 0 && carry_pos == p0 - 1 && !carry_done) s->rows(s->L, (int)s->buf.size(), carry_pos);
    for (int j = 0; j + 1 < n; j++) s->rows(s->L, (int)s->buf.size(), p0 + j);
    carry_pos = p0 + n - 1, carry_done = false;
    if (s->sh.head == 4) s->put((int)s->buf.size() - 1, 0, carry_pos), s->buf.back()[7] = (float)carry_pos;
}
void Head::flush(stbl_model *m) {
    if (!pend_n) return;
    const int n = pend_n;
    pend_n = 0;
    if (s->sh.head == 1) for (int j = 0; j < n; j++) s->rows(s->L, (int)s->buf.size(), pend_p0 + j);
    else next(m, pend_p0, n);
}
void Head::sync(stbl_model *m) {
    pend_n = 0, carry_pos = -1, carry_done = false;
    if (s->sh.head == 4 && m->pos > 0 && s->buf.back()[7] == (float)(m->pos - 1)) carry_pos = m->pos - 1;
}

int fails = 0;
std::map<std::string, std::pair<int, int>> tally;  // per check: runs, failed
void say(const char *check, const Shape &s, int n, int way, bool ok, const char *why = "") {
    auto &t = tally[check];
    t.first++, t.second += !ok, fails += !ok;
    if (!ok && t.second <= 6) printf("FAIL %s: %s, %d positions, way %d %s\n", check, s.name, n, way, why);
}

const Shape kShapes[] = {
    {"window + groups + history + window head", 128, 4, 0, 1, 1}, {"window + groups", 32, 4, 0, 1, 0}, {"ratio 8", 128, 8, 0, 1, 1},
    {"recurrent + carry", 0, 4, 11, 1, 2}, {"recurrent + carry with rings", 0, 4, 11, 0, 3}, {"recurrent + saved carry", 0, 1, 14, 0, 4},
    {"window only", 135, 1, 0, 0, 1}};

// The block copy at `o` against the buffers: written rows as they are, the others zero
bool rows_right(Sim &x, const std::vector<uint8_t> &b, char *why) {
    const float *o = (const float *)(b.data() + kStateHdr * 8 + (x.m.state.hist ? x.m.pos * 8 : 0));
    for (size_t i = 0; i < x.buf.size(); i++) {
        const StateEntry &e = x.m.state.e[i];
        const size_t rows = e.kind == StateKind::kAppend ? (x.m.pos + e.per - 1) / e.per : e.rows;
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < e.row; k++, o++) {
                const bool own = x.at[i][r] < x.m.pos;
                if (*o == (own ? e.p[r * e.row + k] : 0.f)) continue;
                snprintf(why, 200, "entry %zu row %zu float %zu: %g, %s", i, r, k, *o, own ? "written" : "never written");
                return false;
            }
    }
    return true;
}

int main() {
    char why[256] = "";
    for (const Shape &s : kShapes) {
        std::vector<int> ns = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33};
        for (int w : {s.window, s.conv, 2 * s.window})
            for (int d = -1; d <= 1; d++)
                if (w) ns.push_back(w + d);
        for (int n : ns)
            for (int way = 0; way < 3; way++)
                for (int drafted = 0; drafted < 2; drafted++) {
                    Sim used(s, 512), fresh(s, 512);
                    used.feed(400, 2), used.reset(2);
                    fresh.tag = 2;
                    for (Sim *x : {&used, &fresh}) {
                        x->feed(n, way);
                        if (drafted) x->draft(3);  // saved after a draft round: the carry's rows are written
                    }
                    if (used.head) used.head->flush(&used.m);
                    const auto before = used.buf;
                    const auto a = used.save(), b = fresh.save();
                    say("rows", s, n, way, rows_right(used, a, why), why);
                    say("buffers", s, n, way, before == used.buf);
                    say("fresh", s, n, way, a == b);
                    // the state loaded where another sequence was, and gone on with
                    Sim on(s, 512);
                    on.feed(300, 2), on.reset(2);
                    on.at = used.at;
                    state_load(&on.m, a.data(), a.size());
                    fresh.feed(37, 2), on.feed(37, 2);
                    const auto c = fresh.save(), d = on.save();
                    const auto main_rows = [&](const Sim &x) {
                        size_t f = 0;
                        for (int i = 0; i < x.L; i++)
                            f += x.m.state.e[i].row * (x.m.state.e[i].kind == StateKind::kAppend ? (x.m.pos + x.m.state.e[i].per - 1) / x.m.state.e[i].per : x.m.state.e[i].rows);
                        return kStateHdr * 8 + (x.m.state.hist ? x.m.pos * 8 : 0) + f * 4;
                    };
                    const bool whole = s.head < 2 || s.head == 4 || drafted || n == 0;
                    say("load", s, n, way, c.size() == d.size() && !memcmp(c.data(), d.data(), whole ? c.size() : main_rows(fresh)) &&
                                               rows_right(on, d, why), why);
                }
    }
    for (auto &t : tally) printf("%s %s: %d of %d\n", t.second.second ? "FAIL" : "ok", t.first.c_str(), t.second.first - t.second.second, t.second.first);
    return fails ? 1 : 0;
}
'''

OWN = "e.kind == StateKind::kRecurrent && pos > 0 ? rows : std::min(pos / e.per, rows)"
HEAD = "if (u >= 0 && u / e.per < rows && e.layer >= m->c.layers && (app || e.kind == StateKind::kRing))"
LEFT_OUT = {  # one kind of row not zeroed: (the text of core/state.cu, in its place)
    "rings and slots": (OWN, "app ? pos / e.per : e.kind == StateKind::kRecurrent && pos == 0 ? 0 : rows"),
    "slots": (OWN, "e.kind == StateKind::kSlot ? rows : " + OWN),
    "incomplete groups": (OWN, "app ? rows : " + OWN),
    "a recurrent state at position 0": (OWN, "e.kind == StateKind::kRecurrent ? rows : " + OWN),
    "the draft head's unwritten position": (HEAD, "if (false)"),
    "the draft head's rings": (HEAD, HEAD.replace("(app || e.kind == StateKind::kRing)", "app")),
    "the draft head's group": (HEAD, HEAD.replace("(app ||", "((app && e.per == 1) ||")),
}


def part(path, start, end):
    s = open(os.path.join(HERE, "core", path)).read()
    if s.count(start) != 1 or end not in s[s.index(start):]:
        sys.exit(f"core/{path}: no {start!r}")
    a = s.index(start)
    return s[a:s.index(end, a)]


def run(root, name, state):
    src, exe = os.path.join(root, name + ".cpp"), os.path.join(root, name)
    code = DRIVER.replace("STATE_CU", state).replace("RESET_CU", part("engine_api.cu", "void stbl_reset(", "\n}\n") + "\n}\n")
    code = code.replace("UNWRITTEN", part("drafter.h", "virtual int unwritten()", "\n"))
    open(src, "w").write(code)
    r = subprocess.run([CXX, "-O1", "-std=c++17", "-I", HERE, src, "-o", exe], capture_output=True, text=True, timeout=600)
    if r.returncode:
        sys.exit(f"the driver does not build: {(r.stdout + r.stderr)[-3000:]}")
    return subprocess.run([exe], capture_output=True, text=True, timeout=600)


def main():
    state = part("state.cu", "constexpr int64_t kStateMagic =", "// The cached experts, the most used first")
    root = tempfile.mkdtemp(prefix="stbl-state-")
    r = run(root, "driver", state)
    print(r.stdout + r.stderr, end="")
    bad = r.returncode != 0 or sum(ln.startswith("ok ") for ln in r.stdout.splitlines()) != 4
    for i, (what, (a, b)) in enumerate(LEFT_OUT.items()):
        if state.count(a) != 1:
            sys.exit(f"core/state.cu: no {a!r}")
        r = run(root, f"without{i}", state.replace(a, b))
        caught = r.returncode == 1 and "FAIL fresh" in r.stdout and "FAIL rows" in r.stdout
        bad |= not caught
        print(f"{'ok' if caught else 'FAIL'} counter-example: {what} not zeroed: {'caught' if caught else f'NOT caught (exit {r.returncode})'}")
    print(f"work: {root}")
    print("test_state: " + ("FAILED" if bad else "all hold"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
