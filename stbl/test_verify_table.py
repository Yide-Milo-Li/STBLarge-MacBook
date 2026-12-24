"""The verify table on the CPU: no GPU, no engine library, no model.
  - core/verify_table.h (a C++ driver built against it): the table from the measured forwards (per width the median, then the
    least-squares non-decreasing fit to the medians), its verify.json entry written and read back, the entries of other keys
    kept, entries refused when they are of another version, short, falling or flat; the key changes with the machine, the
    checkpoint directory and the library, and holds no quote, backslash or line end; the slope of a table.
  - core/verify_table.cu built on a stand-in model whose forwards sleep: measured and kept, read at the next open; measured again
    after a table of another library, a broken file or STBL_CALIB=redo; a state directory that cannot be written; flat once, flat
    twice; too short a context, too little text, a forward that fails, the library's file gone: nothing in effect and nothing kept;
    a full disk: the old file as it was and no file left open.
  - run.first_run: the model closed and opened again once after a measurement, whatever came of it, and not measured again (a version
    that does is caught); not opened again when no forward ran.
  - run.verify_floor: only the models whose model.json sets "verify_table" have a table; on each of the others the price of every
    pass is bit for bit the fit's own. With a table no pass is priced below its slope. Every way it can fail leaves the run going.
  - run.VerifyCost: one line, once, where a model that has a table runs without one; none on another model.
usage: python3 stbl/test_verify_table.py   (exit 0 when all hold; c++ builds the drivers: CXX overrides it)"""
import contextlib
import io
import json
import os
import random
import re
import shutil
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
    const std::vector<double> stair{160, 300, 430, 460, 640, 680, 920, 920}, level(kWidths, 5.0);
    printf(", \"refuse_flat\": %d, \"slope\": %.12f", refused(line(key0, level, 1, 512)), slope(stair));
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
    check("entry.refused", all(d[k] == 1 for k in ("refuse_version", "refuse_seven", "refuse_falling", "refuse_zero", "refuse_flat", "refuse_plain")),
          {k: d[k] for k in d if k.startswith("refuse")})
    check("key.clean_and_distinct", all(d[k] == 1 for k in ("key_clean", "key_lib", "key_bytes", "key_ckpt", "key_machine")),
          {k: d[k] for k in d if k.startswith("key_")})
    # by hand: 160 300 430 460 640 680 920 920 about their mean, times -3.5 .. 3.5, is 4675; the squares are 42
    check("slope.least_squares", abs(d["slope"] - 4675 / 42) < 1e-9, d["slope"])
    mj, me = json.loads(d["merged"]), json.loads(d["merged_empty"])
    check("file.merged", list(mj) == ["other A", "other B", d["key"]] and mj[d["key"]]["verify_ms"] == mj["other A"]["verify_ms"]
          and mj["other B"]["prompt"] == 64 and list(me) == [d["key"]], d["merged"])


ENGINE = r'''
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "core/crc32c.h"
constexpr int kMaxPos = 8;
struct Recipe { const char *name() const { return "standin"; } };
struct stbl_model { struct { std::vector<std::string> paths; } f; Recipe r, *recipe = &r; int ctx = 4096, pos = 0, fed = 0, resets = 0, fail = 0, fwd = 0; std::string err, how, host = "spark"; std::vector<int> seen; };
namespace {
std::string state_dir() { return getenv("STBL_STATE_DIR"); }
std::string calib_key(const stbl_model *m) { return m->host + " | 259:2 DRIVE | GPU"; }
}
extern "C" {
int stbl_verify_table(stbl_model *m, const int *ids, int n);
void stbl_reset(stbl_model *m) { m->pos = 0, m->resets++; }
int stbl_prefill(stbl_model *m, const int *ids, int n, float *) { m->pos = n, m->fed++; m->seen.push_back(ids[0]); return 0; }
int stbl_step_n(stbl_model *m, const int *ids, int n, float *, int *) {
    if (m->fail && ++m->fwd == m->fail) { m->err = "a read failed"; return -1; }
    if (m->pos + n > m->ctx) { m->err = "context full"; return -1; }
    m->seen.push_back(ids[0]);
    // rising: a further position costs 1 ms; flat: wider forwards take less; once: flat in the first measurement only
    const bool flat = m->how == "flat" || (m->how == "once" && m->fed == 1);
    std::this_thread::sleep_for(std::chrono::microseconds(flat ? 9000 - 1000 * n : 1000 + 1000 * n));
    m->pos++;  // (the one position kept)
    return 0;
}
int stbl_rollback(stbl_model *, int) { return 0; }
}
#include "core/verify_table.cu"
static int files() { int n = 0; for (int i = 0; i < 256; i++) n += fcntl(i, F_GETFD) != -1; return n; }
int main(int c, char **v) {  // <checkpoint file> <ctx> <tokens> <how> <host> <failing forward>
    stbl_model m;
    m.f.paths = {v[1]}, m.ctx = atoi(v[2]), m.how = v[4], m.host = v[5], m.fail = atoi(v[6]);
    std::vector<int> ids(atoi(v[3]));
    for (size_t i = 0; i < ids.size(); i++) ids[i] = (int)i;
    if (m.how == "gone") unlink(v[0]);
    if (m.how == "full") {  // no room for the whole file
        signal(SIGXFSZ, SIG_IGN);
        const struct rlimit r{5000, 5000};
        setrlimit(RLIMIT_FSIZE, &r);
    }
    const int before = files();
    setenv("STBL_VERIFY_SLOPE", "9", 1);  // another load's
    verify_table_open(&m);
    const char *a = getenv("STBL_VERIFY_SLOPE");
    const std::string open = a ? a : "";
    const int r = m.how == "open" ? 9 : stbl_verify_table(&m, ids.data(), (int)ids.size());
    const char *b = getenv("STBL_VERIFY_SLOPE");
    std::vector<int> u = m.seen;
    std::sort(u.begin(), u.end());
    const bool fresh = std::unique(u.begin(), u.end()) == u.end();
    printf("{\"open\": %s, \"r\": %d, \"after\": %s, \"pos\": %d, \"measured\": %d, \"fresh\": %d, \"fds\": %d, \"err\": \"%s\"}\n", open.empty() ? "null" : open.c_str(), r, b ? b : "null", m.pos, m.fed, fresh, files() - before, m.err.c_str());
}
'''


def engine():
    # realpath: a temporary directory may itself be behind a link
    root = os.path.realpath(tempfile.mkdtemp(prefix="stbl-verify-engine-"))
    src, exe, exe2, ck = (os.path.join(root, x) for x in ("driver.cpp", "driver", "driver2", "model.safetensors"))
    open(src, "w").write(ENGINE), open(ck, "w").close()
    for out, more in ((exe, []), (exe2, ["-DOTHER_LIBRARY", "-g"])):
        r = subprocess.run([CXX, "-O1", "-std=c++17", "-pthread", "-I", HERE, *more, src, "-o", out, "-ldl"], capture_output=True, text=True, timeout=600)
        if r.returncode:
            sys.exit(f"the engine driver does not build: {(r.stdout + r.stderr)[-1500:]}")

    def go(state, how="rising", ctx=4096, n=4000, host="spark", fail=0, lib=exe, redo=False):
        env = {**os.environ, "STBL_STATE_DIR": os.path.join(root, state)}
        env.pop("STBL_CALIB", None)
        if redo:
            env["STBL_CALIB"] = "redo"
        r = subprocess.run([lib, ck, str(ctx), str(n), how, host, str(fail)], capture_output=True, text=True, timeout=120, env=env)
        if r.returncode:
            sys.exit(f"the engine driver failed (exit {r.returncode}): {r.stderr[-800:]}")
        try:
            kept = open(os.path.join(root, state, "verify.json")).read()
        except OSError:
            kept = None
        return json.loads(r.stdout), r.stderr, kept

    def ms(x):
        return x is not None and 0.0005 < x < 0.003  # (the stand-in's 1 ms a position, on a machine that may be busy)
    v, log, kept = go("a/b")
    check("engine.measured_and_kept", v["r"] == 1 and v["open"] is None and ms(v["after"]) and v["pos"] == 0 and v["measured"] == 1 and v["fresh"] and len(json.loads(kept)) == 1
          and "a further position is priced at" in log, [v, log.strip()[-160:]])
    o, log, _ = go("a/b", "open")
    y = next(iter(json.loads(kept).values()))["verify_ms"]
    want = sum((i - 3.5) * (x - sum(y) / 8) for i, x in enumerate(y)) / 42 / 1e3
    check("engine.read_at_open", o["open"] == v["after"] and abs(o["open"] - want) < 1e-15 and o["measured"] == 0 and "verify table (" in log, [o, want])
    other = [go("a/b", "open", host="else")[0], go("a/b", "open", lib=exe2)[0]]
    check("engine.other_machine_or_library_not_read", all(x["open"] is None and x["after"] is None for x in other), other)
    v, log, both = go("a/b", lib=exe2)
    check("engine.other_library_measured_beside", v["r"] == 1 and len(json.loads(both)) == 2 and go("a/b", "open")[0]["open"] == o["open"], len(json.loads(both)))
    v, log, again = go("a/b", redo=True)
    check("engine.redo", v["open"] == o["open"] and v["r"] == 1 and "; was " in log and len(json.loads(again)) == 2, log.strip()[-200:])
    for name, text in (("cut", kept[:len(kept) // 2]), ("noise", "\\x00\\x01 not a table\\n"), ("flat", re.sub(r"(?<=ms\": \[)[^]]*", ", ".join(["5.000"] * 8), kept))):
        os.makedirs(os.path.join(root, name))
        open(os.path.join(root, name, "verify.json"), "w").write(text)
        v, log, now = go(name)
        check(f"engine.file_{name}_measured_again", text != kept and v["open"] is None and v["r"] == 1 and ms(v["after"]) and go(name, "open")[0]["open"] == v["after"], v)
    open(os.path.join(root, "file"), "w").close()
    v, log, now = go("file/state")
    check("engine.unwritable_used_not_kept", v["r"] == 1 and ms(v["after"]) and now is None and "cannot write" in log and "(not kept)" in log, log.strip()[-200:])
    v, log, now = go("once", "once")
    check("engine.flat_once_measured_again", v["r"] == 1 and ms(v["after"]) and v["measured"] == 2 and v["fresh"] and now, v)
    v, log, now = go("twice", "flat")
    check("engine.flat_twice_none", v["r"] == 0 and v["after"] is None and v["measured"] == 2 and v["pos"] == 0 and now is None, v)
    for name, kw, word in (("context", dict(ctx=56), "too short"), ("text", dict(n=700), "tokens of text needed"), ("forward", dict(fail=20), "a read failed")):
        v, log, now = go("bad-" + name, **kw)
        check(f"engine.{name}_refused", v["r"] == -1 and v["after"] is None and v["pos"] == 0 and now is None and word in v["err"], v)
    moved = {}
    for i, e in enumerate((exe, exe2)):  # the library's file gone after it was loaded: neither read nor kept
        shutil.copy(e, e + "-gone")
        moved[i] = go("gone", "gone", lib=e + "-gone")
    os.makedirs(os.path.join(root, "gone2"))
    open(os.path.join(root, "gone2", "verify.json"), "w").write(kept)
    shutil.copy(exe, exe + "-gone")
    seen = go("gone2", "gone", lib=exe + "-gone")
    check("engine.library_file_gone", all(v["r"] == -1 and v["after"] is None and v["measured"] == 0 and now is None and "cannot be read" in v["err"] for v, _, now in (*moved.values(), (*seen[:2], None)))
          and seen[0]["open"] is None and "no verify table read" in seen[1] and seen[2] == kept, [moved, seen[0]])
    os.makedirs(os.path.join(root, "full"))
    many = "{\n" + ",\n".join(kept.splitlines()[1].replace("lib ", f"lib {i}x") for i in range(60)) + "\n}\n"
    open(os.path.join(root, "full", "verify.json"), "w").write(many)
    v, log, now = go("full", "full")
    check("engine.disk_full_file_closed", v["fds"] == 0 and v["r"] == 1 and now == many and "cannot write" in log and os.listdir(os.path.join(root, "full")) == ["verify.json"], [v, log.strip()[-160:]])
    v, _, now = go("small", ctx=57)
    check("engine.least_context", v["r"] == 1 and now is not None, v)


def slope(s):
    """The engine's setenv: None as unset."""
    os.unsetenv("STBL_VERIFY_SLOPE") if s is None else os.putenv("STBL_VERIFY_SLOPE", repr(s))


class Lib:
    """stbl_verify_table and stbl_error as the engine answers a call that measures: r, and the slope in effect when r is 1."""

    def __init__(self, r, err="", ran=False):  # ran: a call that fails has read experts into the cache before
        self.calls = []

        def table(m, ids, n):
            self.calls.append([ids[i] for i in range(n)])
            slope(0.0158 if r == 1 else None)
            return r
        self.stbl_verify_table, self.stbl_error = table, lambda m: err.encode()
        self.stbl_cache_free_slots = lambda m: 100 - (40 if ran and self.calls else 0)


class Tok:
    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]


def passes(seed, n=400):
    """(positions, seconds) of n passes: mixed widths, then mostly one width with slow narrow ones among them."""
    r = random.Random(seed)
    out = []
    for i in range(n):
        w = r.randint(1, 8) if i < n // 2 else 6 if r.random() < 0.95 else 1
        out.append((w, r.uniform(0.05, 0.4) if w == 1 else 0.06 + 0.02 * w * r.uniform(0.2, 1.8)))
    return out


def fits(cost, ps):
    out = [cost.fit()]
    for w, t in ps:
        cost.add(w, t)
        out.append(cost.fit())
    return out


def own_fit(ps, a=0.10, s=0.025):
    """The fit without a floor, written out on its own (a least slope of 0.0)."""
    p, q = [0.0] * 5, [0.0] * 5
    for n in (2, 4):
        t = a + s * n
        for i, v in enumerate((2.0, 2.0 * n, 2.0 * n * n, 2.0 * t, 2.0 * n * t)):
            p[i] += v
    out = []
    for w, t in [(None, None), *ps]:
        if w is not None:
            q = [v * 0.97 for v in q]
            for i, v in enumerate((1.0, 1.0 * w, 1.0 * w * w, 1.0 * t, 1.0 * w * t)):
                q[i] += v
        k, kn, knn, kt, knt = (x + y for x, y in zip(q, p))
        z = max((k * knt - kn * kt) / (k * knn - kn * kn), 0.0)
        out.append(((kt - z * kn) / k, z))
    return out


def quiet(f, *a):
    e = io.StringIO()
    with contextlib.redirect_stderr(e):
        quiet.r = f(*a)
    return e.getvalue()


def chosen():
    import model_registry as M
    import run
    keep, M.model_type = M.model_type, lambda ckpt: ckpt  # the model_type in place of a checkpoint directory
    try:
        marked = [t for t, v in M.MODELS.items() if v.get("verify_table") is True]
        rows, ps = {}, [passes(k) for k in range(8)]
        for t in M.MODELS:
            slope(0.5)  # left by another load: an unmarked model does not use it
            lib = Lib(1)
            if t in marked:
                slope(None)
            quiet(run.verify_floor, lib, 1, Tok(), t)
            rows[t] = (len(lib.calls), all(fits(run.VerifyCost(), p) == own_fit(p) for p in ps), min(s for p in ps for _, s in fits(run.VerifyCost(), p)))
        check("floor.by_model_json", marked == ["deepseek_v41"] and all(rows[t][0] == (t in marked) for t in rows), {t: r[0] for t, r in rows.items()})
        check("floor.unmarked_bit_for_bit", all(rows[t][1] for t in rows if t not in marked) and len(rows) - len(marked) >= 5, f"{sum(map(len, ps))} passes on each of {[t for t in rows if t not in marked]}")
        check("floor.marked_not_below (and the fit alone is, counter-example)", rows[marked[0]][2] == 0.0158 and rows["glm5_next"][2] == 0.0, {t: r[2] for t, r in rows.items()})
        slope(0.0158)
        both = [(f, g) for p in ps for f, g in zip(fits(run.VerifyCost(), p), own_fit(p))]
        check("floor.above_it_unchanged", all(f == g for f, g in both if g[1] > 0.0158) and all(f[1] == 0.0158 for f, g in both if g[1] <= 0.0158),
              f"{sum(g[1] > 0.0158 for _, g in both)} above, {sum(g[1] <= 0.0158 for _, g in both)} at the floor")
        c = [run.VerifyCost(0.09, 0.02, shape=True), run.VerifyCost(0.09, 0.02, shape=True, floor=0.0)]
        check("floor.not_with_shape", fits(c[0], ps[0]) == fits(c[1], ps[0]), "a recipe's shape is priced as before")
        os.environ["STBL_CALIB"] = "redo"
        lib = Lib(1)
        quiet(run.verify_floor, lib, 1, Tok(), marked[0])
        del os.environ["STBL_CALIB"]
        kept = Lib(1)
        quiet(run.verify_floor, kept, 1, Tok(), marked[0])
        check("floor.kept_not_measured_redo_is", not kept.calls and len(lib.calls) == 1, [len(kept.calls), len(lib.calls)])
        fed = {}
        for mode, r in ((None, 1), ("redo", 0), ("0", 1)):
            slope(None)
            os.environ.pop("STBL_CALIB", None)
            if mode:
                os.environ["STBL_CALIB"] = mode
            z = Lib(r)
            fed[mode] = (quiet(run.verify_floor, z, 1, Tok(), marked[0]), quiet.r, len(z.calls))
        del os.environ["STBL_CALIB"]
        slope(0.0158)  # (a kept table the engine put in effect)
        os.environ["STBL_CALIB"] = "0"
        zero = (quiet(run.verify_floor, Lib(1), 1, Tok(), marked[0]), run.slope_floor())
        del os.environ["STBL_CALIB"]
        check("floor.calib_0_not_used", "STBL_CALIB=0" in zero[0] and zero[1] == 0.0, zero)
        check("floor.calib_0_measures_nothing", fed["0"][1:] == (False, 0) and "STBL_CALIB=0" in fed["0"][0], fed["0"])
        check("floor.says_whether_a_forward_ran", fed[None][1:] == (True, 1) and fed["redo"][1:] == (True, 1), {k: v[1:] for k, v in fed.items()})
        parts = [[ord(c) for c in open(os.path.join(os.path.dirname(HERE), p), encoding="utf-8").read()] for p in run.VERIFY_TEXT]
        ids = lib.calls[0]
        check("floor.text", ids[:64] == parts[0][:64] and ids[64:128] == parts[1][:64] and ids[128:192] == parts[2][:64] and len(ids) == sum(map(len, parts)), f"{len(ids)} tokens, the engine's docs and run.py in turn")
        text = run.VERIFY_TEXT
        for name, lib, txt, word in (("refused", Lib(-1, "a context of 56 positions is too short"), text, "too short"), ("flat", Lib(0), text, "took no longer"), ("no_text", Lib(1), ("docs/no-such-file.md",), "no-such-file")):
            slope(None)
            run.VERIFY_TEXT = txt
            try:
                e = quiet(run.verify_floor, lib, 1, Tok(), marked[0])
            finally:
                run.VERIFY_TEXT = text
            check(f"floor.{name}_goes_on", word in e and "no verify table" in e and fits(run.VerifyCost(), ps[1]) == own_fit(ps[1]), e.strip().splitlines()[-1])
        slope(None)
        check("floor.library_before_it", quiet(run.verify_floor, object(), 1, Tok(), marked[0]) == "" and run.slope_floor() == 0.0, "no table, no line")
        said = {}
        for name, ckpt, s, env, told in (("no table", marked[0], None, {"STBL_DSPARK": "1"}, False), ("table", marked[0], 0.0158, {"STBL_DSPARK": "1"}, False), ("other model", "glm5_next", None, {"STBL_DSPARK": "1"}, False),
                                         ("no drafts", marked[0], None, {"STBL_DSPARK": "0"}, False), ("STBL_CALIB=0", marked[0], 0.0158, {"STBL_DSPARK": "1", "STBL_CALIB": "0"}, False), ("reason given", marked[0], None, {"STBL_DSPARK": "1"}, True)):
            run.VerifyCost._said_floor, run.Tok.ckpt = False, ckpt
            os.environ.update(env)
            slope(s)
            if told:
                quiet(run.verify_floor, Lib(0), 1, Tok(), ckpt)
            said[name] = quiet(lambda: [run.VerifyCost() for _ in range(3)]).count("no verify table in effect")
            for k in env:
                del os.environ[k]
        run.Tok.ckpt = None
        slope(None)
        check("cost.line_without_a_table", said == {"no table": 1, "table": 0, "other model": 0, "no drafts": 0, "STBL_CALIB=0": 1, "reason given": 0}, said)
        for bad in ("x", "nan", "inf", "-1", "0", ""):
            os.putenv("STBL_VERIFY_SLOPE", bad)
            if run.slope_floor() != 0.0:
                check("floor.bad_value", False, bad)
    finally:
        M.model_type = keep
        slope(None)


def reopened():
    """run.first_run on a stand-in engine that notes its calls: open (the kept table in effect, or none), measure, close, the slope used."""
    import model_registry as M
    import run

    def start(kind, first=run.first_run):
        """One process's start; returns the calls in order, then the slope in effect. "redo ...": STBL_CALIB=redo over an older table."""
        kind, redo = kind.removeprefix("redo "), kind.startswith("redo ")
        log, disk = [], [0.0149] if redo else [0.0158] if kind == "kept" else []

        class E(Lib):
            def __init__(self):
                super().__init__({"flat": 0, "fails": -1, "refused": -1}.get(kind, 1), err="x", ran=kind == "fails")
                f = self.stbl_verify_table

                def table(m, ids, n):
                    log.append(f"measure {m}")
                    r = f(m, ids, n)
                    if r == 1 and kind != "unwritable":
                        disk.append(0.0158)
                    return r
                self.stbl_verify_table = table

                def close(m):
                    log.append(f"close {m}")
                self.stbl_close = close

        def load():
            m = 1 + sum(x.startswith("open") for x in log)
            log.append(f"open {m}")
            slope(disk[-1] if disk else None)
            return m
        if redo or kind == "calib 0":
            os.environ["STBL_CALIB"] = "redo" if redo else "0"
        try:
            quiet(lambda: log.append(f"use {first(E(), load(), Tok(), 'glm5_next' if kind == 'unmarked' else 'deepseek_v41', load)}"))
            return log, run.slope_floor()
        finally:
            os.environ.pop("STBL_CALIB", None)
            slope(None)
    keep, M.model_type = M.model_type, lambda ckpt: ckpt
    try:
        again, once = ["open 1", "measure 1", "close 1", "open 2", "use 2"], ["open 1", "use 1"]
        want = {"measured": (again, 0.0158), "unwritable": (again, 0.0158), "flat": (again, 0.0), "fails": (again, 0.0),
                "refused": (["open 1", "measure 1", "use 1"], 0.0), "redo measured": (again, 0.0158), "redo unwritable": (again, 0.0158), "redo flat": (again, 0.0), "redo fails": (again, 0.0), "kept": (once, 0.0158), "calib 0": (once, 0.0), "unmarked": (once, 0.0)}
        got = {k: start(k) for k in want}
        check("first_run.once_in_order", got == want, got)

        def wrong(lib, m, tok, ckpt, load):  # measures again after the second open
            m = run.first_run(lib, m, tok, ckpt, load)
            return run.first_run(lib, m, tok, ckpt, load)
        bad = {k: start(k, wrong) for k in want}
        check("first_run.measured_again_is_caught (counter-example)", [k for k in want if bad[k] != want[k]] == ["flat", "fails", "refused", "redo measured", "redo unwritable", "redo flat", "redo fails"] and bad["flat"][0].count("open 3") == 1, bad)
    finally:
        M.model_type = keep


def main():
    header()
    engine()
    chosen()
    reopened()
    if FAILS:
        sys.exit(f"test_verify_table: failed: {', '.join(FAILS)}")
    print("test_verify_table: all hold")


if __name__ == "__main__":
    main()
