"""The verify table's host side on the CPU: no GPU, no engine library, no model.
  - core/verify_table.h (a C++ driver built against it): the table from the measured forwards (per width the median, then the
    least-squares non-decreasing fit to the medians), its verify.json entry written and read back, the entries of other keys
    kept, entries refused when they are of another version, short, or not non-decreasing; the key changes with the machine, the
    checkpoint directory and the library, and holds no quote, backslash or line end; the straight line through a table.
  - stbl/run.py: drafts_to_verify picks the draft count with the least expected seconds per token under the table (against every
    count tried); a table with steeper steps verifies no more drafts; batch_share is the table for one request, and a batched round's
    members' seconds for the columns they take add up to the table's seconds of all the columns.
  - run.verify_table on a stand-in library: a table kept is read and no text is made; with none kept the text given is the engine's
    docs and code, 64 tokens of each in turn; the engine's refusal and a missing text file end the run with their reason.
usage: python3 stbl/test_verify_table.py   (exit 0 when all hold; c++ builds the driver: CXX overrides it)"""
import ctypes
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CXX = os.environ.get("CXX", "c++")
FAILS = []

DRIVER = r'''
#include <cstdio>
#include <string>
#include <vector>
#include "core/verify_table.h"
using namespace stblvt;

static std::string esc(const std::string &s) {
    std::string o;
    for (char c : s) o += c == '"' || c == '\\' ? std::string("\\") + c : c == '\n' ? std::string("\\n") : std::string(1, c);
    return o;
}

int main() {
    // shape: widths 1 .. 8, five samples each (seconds), width 5 below widths 3 and 4 (pooled with them), width 2 an even count
    std::vector<std::vector<double>> sec(kWidths);
    for (int w = 1; w <= kWidths; w++)
        for (int r = 0; r < 5; r++) sec[w - 1].push_back((60 + 20 * w + (r == 2 ? 0 : (r < 2 ? -5 : 7))) / 1e3);
    sec[4] = {0.05, 0.06, 0.07, 0.08, 0.09};
    sec[1] = {0.090, 0.100, 0.110, 0.400};
    const std::vector<double> ms = shape(sec);
    printf("{\"shape\": [");
    for (int i = 0; i < kWidths; i++) printf("%s%.6f", i ? ", " : "", ms[i]);
    const std::string key0 = key("spark | 259:2 DRIVE | GPU", "deepseek_v41", "/m/DeepSeek", 0xabcdef01u, 123456u);
    const std::string line0 = line(key0, ms, 24.25, 512);
    std::string k;
    std::vector<double> back;
    const bool ok0 = parse(line0, k, back);
    printf("], \"key\": \"%s\", \"line\": \"%s\", \"parsed\": %d, \"parsed_key_same\": %d, \"back\": [", esc(key0).c_str(), esc(line0).c_str(), ok0,
           k == key0);
    for (size_t i = 0; i < back.size(); i++) printf("%s%.6f", i ? ", " : "", back[i]);
    // refused entries
    auto refused = [&](std::string ln) {
        std::string kk;
        std::vector<double> v;
        return !parse(ln, kk, v);
    };
    std::string other_version = line0;
    other_version.replace(other_version.find("\"verify_version\": 2"), 19, "\"verify_version\": 1");  // an entry of the method before
    std::vector<double> seven(ms.begin() + 1, ms.end()), falling(ms), zero(ms);
    falling[0] = 999, zero[0] = 0;
    printf("], \"refuse_version\": %d, \"refuse_seven\": %d, \"refuse_falling\": %d, \"refuse_zero\": %d, \"refuse_plain\": %d", refused(other_version),
           refused(line(key0, seven, 1, 512)), refused(line(key0, falling, 1, 512)), refused(line(key0, zero, 1, 512)), refused("{"));
    // keys
    const std::string q = key("spark", "r", "/m/a\"b\\c\nd", 1, 2);
    printf(", \"key_clean\": %d, \"key_lib\": %d, \"key_bytes\": %d, \"key_ckpt\": %d, \"key_machine\": %d",
           q.find('"') == std::string::npos && q.find('\\') == std::string::npos && q.find('\n') == std::string::npos,
           key0 != key("spark | 259:2 DRIVE | GPU", "deepseek_v41", "/m/DeepSeek", 0xabcdef02u, 123456u),
           key0 != key("spark | 259:2 DRIVE | GPU", "deepseek_v41", "/m/DeepSeek", 0xabcdef01u, 123457u),
           key0 != key("spark | 259:2 DRIVE | GPU", "deepseek_v41", "/m/DeepSeek-1017", 0xabcdef01u, 123456u),
           key0 != key("other | 259:2 DRIVE | GPU", "deepseek_v41", "/m/DeepSeek", 0xabcdef01u, 123456u));
    // the straight line: through the 8 widths; a table whose line is below 0 at 1 position stays
    const std::vector<double> stair{160, 300, 430, 460, 640, 680, 920, 920}, l8 = straight(stair), cliff{1, 1, 1, 1, 1, 1, 1, 100};
    printf(", \"line_cliff\": %d, \"line8\": [", straight(cliff) == cliff);
    for (int i = 0; i < kWidths; i++) printf("%s%.6f", i ? ", " : "", l8[i]);
    printf("]");
    // merged: two other entries kept, this key's old entry replaced
    std::vector<double> old(ms);
    for (double &x : old) x *= 2;
    const std::string text = "{\n" + line("other A", ms, 1.0, 512) + ",\n" + line(key0, old, 2.0, 512) + ",\n" + line("other B", ms, 3.0, 64) + "\n}\n";
    const std::string out = merged(text, key0, line0);
    printf(", \"merged\": \"%s\", \"merged_empty\": \"%s\"}\n", esc(out).c_str(), esc(merged("", key0, line0)).c_str());
    return 0;
}
'''


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        FAILS.append(name)


def header():
    root = tempfile.mkdtemp(prefix="stbl-verify-table-")
    src, exe = os.path.join(root, "driver.cpp"), os.path.join(root, "driver")
    open(src, "w").write(DRIVER)
    r = subprocess.run([CXX, "-O1", "-std=c++17", "-I", HERE, src, "-o", exe], capture_output=True, text=True, timeout=600)
    if r.returncode:
        sys.exit(f"the driver does not build: {(r.stdout + r.stderr)[-1500:]}")
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    if r.returncode:
        sys.exit(f"the driver failed (exit {r.returncode}): {r.stderr[-800:]}")
    d = json.loads(r.stdout)
    # by hand: medians 80 105 120 140 70 180 200 220 (width 2 of four: 105); 140 and 70 pool to 105, below 120: 120 140 70 pool to 110
    med = [80.0, 105.0, 110.0, 110.0, 110.0, 180.0, 200.0, 220.0]
    check("shape.median_then_monotone_fit", all(abs(x - y) < 1e-9 for x, y in zip(d["shape"], med)), f"{d['shape']} (expected {med})")
    check("entry.round_trip", d["parsed"] == 1 and d["parsed_key_same"] == 1 and all(abs(x - y) < 1e-3 for x, y in zip(d["back"], med)),
          d["line"])
    check("entry.is_json", isinstance(json.loads("{" + d["line"] + "}")[d["key"]]["verify_ms"], list), "one line of verify.json")
    check("entry.refused", all(d[k] == 1 for k in ("refuse_version", "refuse_seven", "refuse_falling", "refuse_zero", "refuse_plain")),
          {k: d[k] for k in d if k.startswith("refuse")})
    check("key.clean_and_distinct", all(d[k] == 1 for k in ("key_clean", "key_lib", "key_bytes", "key_ckpt", "key_machine")),
          {k: d[k] for k in d if k.startswith("key_")})
    # by hand: the mean of 160 300 430 460 640 680 920 920 is 563.75, the slope 4675 / 42
    line8 = [563.75 + 4675 / 42 * (i - 3.5) for i in range(8)]
    check("draft_line.least_squares", d["line_cliff"] == 1 and all(abs(x - y) < 1e-5 for x, y in zip(d["line8"], line8)), f"{d['line8']}")
    mj, me = json.loads(d["merged"]), json.loads(d["merged_empty"])
    check("file.merged", list(mj) == ["other A", "other B", d["key"]] and mj[d["key"]]["verify_ms"] == mj["other A"]["verify_ms"]
          and mj["other B"]["prompt"] == 64 and list(me) == [d["key"]], d["merged"])


def rule():
    import run
    T = [0.0698, 0.0989, 0.1218, 0.1413, 0.1578, 0.1828, 0.1907, 0.1987]
    rng = random.Random(7)
    worse, n_cases = 0, 0
    for _ in range(400):
        conf = [rng.uniform(-3, 6) for _ in range(rng.randint(1, 7))]
        ds = rng.uniform(0.002, 0.03)
        got = run.drafts_to_verify(conf, T, ds)
        per = []
        acc, tok = 1.0, 1.0
        for n in range(len(conf) + 1):
            if n:
                acc *= 1 / (1 + 2.718281828459045 ** (-(1.15 * conf[n - 1] - 0.1)))
                tok += acc
            per.append((ds + T[n]) / tok)
        worse += per[got] > min(per) + 1e-15
        n_cases += 1
    check("rule.least_seconds_per_token", worse == 0, f"{worse} of {n_cases} drafts' confidences got a count that is not the best")
    confs = [[rng.uniform(-3, 6) for _ in range(5)] for _ in range(100)]
    flat = sum(run.drafts_to_verify(c, [0.1] * 8, 0.01) != 5 for c in confs)
    dear = sum(run.drafts_to_verify(c, [0.07] + [10.0] * 7, 0.01) != 0 for c in confs)
    check("rule.table_decides", flat == 0 and dear == 0, f"every width one price: {flat} of 100 rounds verify fewer than all 5; "
          f"a second position dearer than the tokens can pay: {dear} of 100 verify any")
    one = run.batch_share(T, 1, 0)
    check("batch.one_request_is_the_table", all(abs(one[i] - T[i]) < 1e-15 for i in range(8)), list(one))
    bad = 0
    for R, nds in itertools.product(range(2, 5), range(30)):
        rem, total = 8 - R, 0.0
        for i in range(R):
            cap = -(-rem // (R - i))
            nd = rng.randint(0, cap)
            total += run.batch_share(T, R, 8 - R - rem)[nd]
            rem -= nd
        bad += abs(total - T[8 - rem - 1]) > 1e-12
    check("batch.shares_add_to_the_table", bad == 0, f"{bad} of 90 batched rounds: the members' seconds differ from T(columns)")


class Fn:
    def __init__(self, f):
        self.f = f

    def __call__(self, *a):
        return self.f(*a)


class Lib:
    """stbl_verify_table and stbl_error as the engine answers: kept (a table), none kept (0 without text, then measured), refused."""

    def __init__(self, kept, refuse=None):
        self.kept, self.refuse, self.calls = kept, refuse, []
        self.stbl_verify_table, self.stbl_error = Fn(self._vt), Fn(lambda m: (self.refuse or "").encode())

    def _vt(self, m, ids, n, sec, cap):
        self.calls.append(None if ids is None else [ids[i] for i in range(n)])
        if self.refuse and ids is not None:
            return -1
        if not self.kept and ids is None:
            return 0
        for i in range(8):
            sec[i] = 0.07 + 0.02 * i
        return 8


class Tok:
    def __init__(self):
        self.calls = 0

    def encode(self, text, add_special_tokens=True):
        self.calls += 1
        return [ord(c) for c in text]


def protocol():
    import run
    lib, tok = Lib(kept=True), Tok()
    sec = run.verify_table(lib, 1, tok)
    check("table.kept_read", abs(sec[0] - 0.07) < 1e-12 and abs(sec[7] - 0.21) < 1e-12 and lib.calls == [None] and tok.calls == 0,
          f"calls {len(lib.calls)}, encodes {tok.calls}")
    lib, tok = Lib(kept=False), Tok()
    run.verify_table(lib, 1, tok)
    root = os.path.dirname(HERE)
    parts = [[ord(c) for c in open(os.path.join(root, p), encoding="utf-8").read()] for p in run.VERIFY_TEXT]
    ids = lib.calls[-1] if len(lib.calls) == 2 else []
    check("table.first_run_text", len(lib.calls) == 2 and lib.calls[0] is None and ids[:64] == parts[0][:64] and ids[64:128] == parts[1][:64]
          and ids[128:192] == parts[2][:64] and len(ids) == sum(map(len, parts)), f"{len(ids)} tokens, the engine's docs and run.py in turn")
    for name, lib in (("table.refused_exits", Lib(kept=False, refuse="stbl_verify_table: 728 tokens of text needed, 5 given")),):
        try:
            run.verify_table(lib, 1, Tok())
            check(name, False, "no exit")
        except SystemExit as e:
            check(name, "728 tokens of text needed" in str(e), str(e))
    keep = run.VERIFY_TEXT
    run.VERIFY_TEXT = keep[:2] + ("docs/no-such-file.md",)
    try:
        run.verify_table(Lib(kept=False), 1, Tok())
        check("table.missing_text_exits", False, "no exit")
    except SystemExit as e:
        check("table.missing_text_exits", "docs/no-such-file.md" in str(e) and "git checkout" in str(e), str(e))
    finally:
        run.VERIFY_TEXT = keep


def main():
    header()
    rule()
    protocol()
    if FAILS:
        sys.exit(f"test_verify_table: failed: {', '.join(FAILS)}")
    print("test_verify_table: all hold")


if __name__ == "__main__":
    main()
