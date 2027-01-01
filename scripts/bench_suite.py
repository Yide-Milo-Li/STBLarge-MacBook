"""STBLarge 速度评测套件 suite1：原 5 提示词 + 工具调用 + 多轮智能体会话 + 长输入 + 长输出，全部来自公开基准。

贪心、--spec --conf=auto，解码循环与 stbl/run.py 相同（草稿头 DSpark、按期望时间选草稿数）；每个样本单独一个进程
（专家缓存冷启动，同 run.py）。速度指标：每样本 decode tok/s =（生成 token 数 - 每轮 1）/ 解码秒数（不含预填）；
合并平均 = 全部样本 decode tok/s 的算术平均（每样本一票）。

用法（DIR 默认 STBL_BENCH，否则仓库内 bench/；模型目录 --model DIR，默认 STBL_OFFICIAL，否则 ~/models/DeepSeek-V4.1-Flash-1214）：
  bench_suite.py fetch [--bench DIR]                       下载钉死版本的基准文件（只取用到的样本）
  bench_suite.py build [--bench DIR]                       编码成 token id：DIR/inputs/<样本>.json
  bench_suite.py run OUT NAME [--bench DIR] [--lib SO] [--tokens N]  跑一个样本（N：每轮生成上限）：OUT/NAME.ids.json（逐轮 token id 与文本）、
                                                           OUT/NAME.top.npz（每个生成 token 的前一 / 两名 logit，float16，第 t 轮为 arr_t）、OUT/NAME.json（统计）
  bench_suite.py summary OUT [--bench DIR]                 汇总表与合并平均

多轮会话（tau-*）：不用模拟用户，按数据集记录的轨迹回放——用户话语与工具结果取自轨迹，助手每一轮由模型贪心生成
（停在 EOS 或每轮上限），模型自己的输出留在上下文里（KV 跨轮保留，只预填新增的一段）；新增段的文本 = 官方编码
encode_messages(到下一轮助手之前) 减去 encode_messages(到上一轮助手为止) 的前缀。
"""
import argparse
import ast
import ctypes
import hashlib
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(APP, "stbl"))
import model_registry  # noqa: E402
import backends  # noqa: E402

CKPT = model_registry.default_dir()
BENCH = os.path.expanduser(os.environ.get("STBL_BENCH", os.path.join(APP, "bench")))  # --bench 优先
SYSTEM = "You are a helpful assistant"  # 原 5 提示词沿用的系统提示
PROMPTS = {  # 原 5 提示词
    "c-hashtable": "Write a complete C hash table implementation with string keys, insert, find, delete, and a test main. Output only C code.",
    "py-lru": "用 Python 实现一个线程安全的 LRU 缓存，带过期时间，并写单元测试。",
    "zh-essay": "写一篇八百字的散文，题目是《凌晨三点的实验室》。",
    "en-story": "Write a short story about a lighthouse keeper who finds a message in a bottle from the future.",
    "chat": "我最近总是熬夜，第二天上课很困，有什么实际可行的办法帮我调整作息？",
}

BFCL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/"
TAU = "https://raw.githubusercontent.com/sierra-research/tau-bench/59a200c6d575d595120f1cb70fea53cef0632f6b/"
TAU_TOOLS = ["book_reservation", "calculate", "cancel_reservation", "get_reservation_details", "get_user_details",
             "list_all_airports", "search_direct_flight", "search_onestop_flight", "send_certificate", "think",
             "transfer_to_human_agents", "update_reservation_baggages", "update_reservation_flights",
             "update_reservation_passengers"]  # tau_bench/envs/airline/tools/__init__.py 的 ALL_TOOLS 顺序
LBV2_REV = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"  # zai-org/LongBench-v2 数据集版本（datasets-server 按行取）
LBV2_ROWS = "https://datasets-server.huggingface.co/rows?dataset=zai-org/LongBench-v2&config=default&split=train&length=1&offset="
LBV2_PROMPT = "https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot_cot.txt"
LBW = "https://raw.githubusercontent.com/THUDM/LongWriter/447539b356a8b09760b51eca876e19b6fc1f2dd7/evaluation/longbench_write.jsonl"

# 套件定义：名字、类别、来源、每轮生成上限。改动即换套件版本（suite2 ...），保证以后逐 token 可比。
# 选样规则（先定规则再取样，与速度无关）：
#   工具调用：BFCL v4 simple_python / multiple / parallel 各取第一条（id *_0）。
#   多轮智能体：τ-bench gpt-4o-airline.json 里 reward=1 的轨迹中助手轮数最多的一条（并列取文件中最靠前的）：下标 113。
#   长输入：LongBench v2 按数据集行序，第一条 context 在 [60k, 90k) 字符的（行 21）和第一条在 [100k, 130k) 字符的（行 27），
#           用 0shot_cot 模板；约 16k / 24k token 量级。
#   长输出：LongBench-Write 按文件行序，要求长度 >= 5000 的第一条英文（行 98）和第一条中文（含汉字，行 95）。
SUITE = [
    *({"name": n, "cat": "orig", "src": ["orig", n], "tokens": 1024}
      for n in ("c-hashtable", "py-lru", "en-story", "zh-essay", "chat")),
    {"name": "bfcl-simple_python_0", "cat": "tool", "src": ["bfcl", "simple_python", "simple_python_0"], "tokens": 512},
    {"name": "bfcl-multiple_0", "cat": "tool", "src": ["bfcl", "multiple", "multiple_0"], "tokens": 512},
    {"name": "bfcl-parallel_0", "cat": "tool", "src": ["bfcl", "parallel", "parallel_0"], "tokens": 512},
    {"name": "tau-airline-113", "cat": "agent", "src": ["tau", 113], "tokens": 512},
    {"name": "lbv2-66f39aa7", "cat": "long-in", "src": ["lbv2", 21, "66f39aa7821e116aacb2da76"], "tokens": 512},
    {"name": "lbv2-66fcf2f2", "cat": "long-in", "src": ["lbv2", 27, "66fcf2f2bb02136c067c9169"], "tokens": 512},
    {"name": "lbw-en-98", "cat": "long-out", "src": ["lbw", 98], "tokens": 8192},
    {"name": "lbw-zh-95", "cat": "long-out", "src": ["lbw", 95], "tokens": 8192},
]
CATS = {"orig": "Original 5 prompts", "tool": "Tool calls (BFCL v4)", "agent": "Multi-turn agents (τ-bench trajectory replay)",
        "long-in": "Long input (LongBench v2)", "long-out": "Long output (LongBench-Write)"}


def get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = urllib.request.urlopen(url, timeout=300).read()
        open(path + ".part", "wb").write(data)
        os.replace(path + ".part", path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def fetch(bench):
    for s in SUITE:
        src = s["src"]
        if src[0] == "bfcl":
            print(src[1], get(f"{BFCL}BFCL_v4_{src[1]}.json", f"{bench}/bfcl/BFCL_v4_{src[1]}.json"))
        elif src[0] == "tau":
            print("airline", get(f"{TAU}historical_trajectories/gpt-4o-airline.json", f"{bench}/tau-bench/gpt-4o-airline.json"))
            for t in TAU_TOOLS:
                get(f"{TAU}tau_bench/envs/airline/tools/{t}.py", f"{bench}/tau-bench/tools/{t}.py")
            get(f"{TAU}LICENSE", f"{bench}/tau-bench/LICENSE")
        elif src[0] == "lbv2":
            path = f"{bench}/longbench-v2/{src[2]}.json"
            print(src[2], get(f"{LBV2_ROWS}{src[1]}", path))
            row = json.load(open(path))["rows"][0]["row"]
            assert row["_id"] == src[2], (row["_id"], src)
            get(LBV2_PROMPT, f"{bench}/longbench-v2/0shot_cot.txt")
        elif src[0] == "lbw":
            print("longbench_write", get(LBW, f"{bench}/longbench-write/longbench_write.jsonl"))


def bfcl_tool(f):
    """BFCL 的 OpenAI 函数调用预处理：Python 函数说明加注、名字里的点换成下划线、Gorilla 类型名换成 JSON Schema 类型。"""
    types = {"dict": "object", "float": "number", "tuple": "array", "any": "string", "list": "array", "bool": "boolean"}

    def fix(x):
        if isinstance(x, dict):
            return {k: (types.get(v, v) if k == "type" and isinstance(v, str) else fix(v)) for k, v in x.items()}
        return [fix(v) for v in x] if isinstance(x, list) else x
    f = fix(f)
    f["name"] = f["name"].replace(".", "_")
    f["description"] = f["description"] + " Note that the provided function is in Python 3 syntax."
    return {"type": "function", "function": f}


def tau_tool(path):
    """tau-bench 工具文件里 get_info() 返回的字面量（只用 ast 读，不执行）。"""
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.FunctionDef) and node.name == "get_info":
            return ast.literal_eval(next(n for n in ast.walk(node) if isinstance(n, ast.Return)).value)
    raise ValueError(path)


def build(bench):
    fmt = model_registry.Format(CKPT)  # the model's chat format
    from run import Tok
    tok = Tok(CKPT)

    def enc(msgs):
        return fmt.encode(msgs, "chat")

    os.makedirs(f"{bench}/inputs", exist_ok=True)
    for s in SUITE:
        src, meta = s["src"], {}
        if src[0] == "orig":
            conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[src[1]]}]
            texts = [enc(conv)]
        elif src[0] == "bfcl":
            row = next(r for r in map(json.loads, open(f"{bench}/bfcl/BFCL_v4_{src[1]}.json")) if r["id"] == src[2])
            tools = [bfcl_tool(f) for f in row["function"]]
            conv = [{"role": "system", "content": "", "tools": tools}] + row["question"][0]
            texts = [enc(conv)]
        elif src[0] == "tau":
            ep = json.load(open(f"{bench}/tau-bench/gpt-4o-airline.json"))[src[1]]
            tools = [tau_tool(f"{bench}/tau-bench/tools/{t}.py") for t in TAU_TOOLS]
            msgs = [{"role": "system", "content": ep["traj"][0]["content"], "tools": tools}] + ep["traj"][1:]
            turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
            meta = {"task_id": ep["task_id"], "trial": ep["trial"], "reward": ep["reward"]}
            texts, prev = [], ""
            seg = getattr(fmt.chat, "segment", None)  # 模型自己的切段规则（GLM：轮末的角色 token 由模型生成，已在上下文里）
            for i in turns:
                full = enc(msgs[:i])  # 到这一轮助手之前，以 <｜Assistant｜></think> 结尾
                assert full.startswith(prev), f"{s['name']}: turn at message {i} does not extend the history"
                texts.append(seg(prev, full) if seg and prev else full[len(prev):])
                prev = enc(msgs[:i + 1])  # 含数据集的这一轮助手，只为取下一段的前缀
        elif src[0] == "lbv2":
            row = json.load(open(f"{bench}/longbench-v2/{src[2]}.json"))["rows"][0]["row"]
            p = open(f"{bench}/longbench-v2/0shot_cot.txt").read()
            for k, v in (("$DOC$", row["context"]), ("$Q$", row["question"]), ("$C_A$", row["choice_A"]),
                         ("$C_B$", row["choice_B"]), ("$C_C$", row["choice_C"]), ("$C_D$", row["choice_D"])):
                p = p.replace(k, v.strip())
            meta = {k: row[k] for k in ("_id", "domain", "sub_domain", "difficulty", "length")}
            conv = [{"role": "user", "content": p}]
            texts = [enc(conv)]
        elif src[0] == "lbw":
            row = [json.loads(l) for l in open(f"{bench}/longbench-write/longbench_write.jsonl")][src[1]]
            meta = {"type": row["type"], "length": row["length"]}
            conv = [{"role": "user", "content": row["prompt"]}]
            texts = [enc(conv)]
        ids_of = getattr(fmt.chat, "encode_ids", None)  # an encoder that tokenizes segment by segment (Qwen4): its ids, not the text's
        if not ids_of:
            ids = [tok.encode(texts[0])] + [tok.encode(t, add_special_tokens=False) for t in texts[1:]]
        elif src[0] != "tau":
            ids = [ids_of(conv, "chat")]
        else:  # the turns as the text's: each history's ids extend the previous one's, the model's segment rule at the cut
            ids, prev = [], []
            for i in turns:
                full = ids_of(msgs[:i], "chat")
                assert full[:len(prev)] == prev, f"{s['name']}: turn at message {i} does not extend the history (ids)"
                ids.append(fmt.chat.segment_ids(prev, full) if prev else full)
                prev = ids_of(msgs[:i + 1], "chat")
        json.dump({**s, "meta": meta, "turns": [{"text": t, "ids": i} for t, i in zip(texts, ids)]},
                  open(f"{bench}/inputs/{s['name']}.json", "w"), ensure_ascii=False)
        print(f"{s['name']}: {len(ids)} turns, input {sum(map(len, ids))} tokens "
              f"(first {len(ids[0])}, later max {max(map(len, ids[1:]), default=0)})")


def machine_state():
    """开机时长与开机以来本机跑过的测速进程数（每次 run 往 /dev/shm 里按 boot_id 命名的文件追加一行，重启即清零；
    只数 bench_suite，不数 serve / run.py / 单测）。GPU 读带宽分档随开机以来的引擎启动次数变（2026-11-19 在一台 DGX Spark 上测得），
    所以每个样本的结果都带上它。"""
    try:
        up = float(open("/proc/uptime").read().split()[0])
    except OSError:  # no /proc (macOS): the uptime is not recorded
        up = None
    try:
        boot = open("/proc/sys/kernel/random/boot_id").read().strip()
        path = f"/dev/shm/stblarge-bench-runs-{boot}"
        new = not os.path.exists(path)
        with open(path, "a") as f:
            f.write(f"{time.time():.0f} {os.getpid()}\n")
        if new:
            os.chmod(path, 0o666)
        runs = sum(1 for _ in open(path))
    except OSError:
        runs = None
    free = [0.0, 0.0, 0.0]  # 载入前的空闲内存按块大小（GiB）：< 16 MiB、16 MiB、32 MiB（4 KiB 页的阶 0～11、12、13）
    try:
        for ln in open("/proc/buddyinfo"):
            f = ln.split()
            if "Normal" in f:
                for k, n in enumerate(f[f.index("Normal") + 1:]):
                    free[0 if k < 12 else 1 if k == 12 else 2] += int(n) * (4096 << k) / 2**30
    except OSError:
        pass
    return {"uptime_h": None if up is None else round(up / 3600, 2), "bench_runs_since_boot": runs, "free_lt16_gib": round(free[0], 2),
            "free16_gib": round(free[1], 2), "free32_gib": round(free[2], 2)}


def run(out_path, name, bench, lib_path, tokens=0):
    sys.path[:0] = [os.path.dirname(os.path.abspath(lib_path)), os.path.join(APP, "stbl")]  # 与库同一提交的 run.py 优先
    from run import Tok, VerifyCost, before_stop, drafts_to_verify
    getattr(sys.modules["run"], "noswap", lambda: None)()  # stbl/run.py: out of swap, before the engine opens
    tok = Tok(CKPT)
    eos, eos_ids = tok.eos_token_id, tok.eos_ids  # 补在截断一轮末尾的 EOS；任一个都结束生成
    spec = json.load(open(f"{bench}/inputs/{name}.json"))
    turns, cap = [t["ids"] for t in spec["turns"]], spec["tokens"]
    if tokens:  # --tokens：每轮生成上限再收紧（快速筛查；输出是完整跑法的前缀）
        cap = min(cap, tokens)
    ctx = -(-(sum(map(len, turns)) + len(turns) * (cap + 2) + 64) // 256) * 256
    if os.environ.get("SUITE_CTX"):  # cluster support: a fixed context (a served setup's), at least what the sample needs
        ctx = max(ctx, int(os.environ["SUITE_CTX"]))
    nospec = os.environ.get("SUITE_NOSPEC", "") not in ("", "0")  # SUITE_NOSPEC=1：不用草稿头，每轮只解一个 token（消融）
    if nospec:  # 不载入草稿头；输出头筛选照常（默认它跟着草稿头开）
        os.environ["STBL_DSPARK"] = "0"
        os.environ.setdefault("STBL_HEAD_SCREEN", "1")
    if hasattr(sys.modules["run"], "use_draft"):  # 没有草稿头的检查点：同 SUITE_NOSPEC，每轮只解一个 token
        nospec = not sys.modules["run"].use_draft(CKPT)
    getattr(sys.modules["run"], "use_fast_prefill", lambda c: None)(CKPT)  # 没接快速预填的模型：关掉 STBL_PF_FAST
    os.environ.setdefault("STBL_DSPARK", "1")

    lib = ctypes.CDLL(lib_path)
    backends.metal_kv(lib_path, lib)
    open_model = getattr(lib, backends.open_entry(lib_path, None, lib, 0, ctx=ctx))
    open_model.restype = ctypes.c_void_p
    open_model.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "stbl_head_screen_mode"):
        lib.stbl_head_screen_mode.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "stbl_draft_lazy"):  # STBL_DRAFT_LAZY：引擎内按同一规则逐个决定草稿（stbl_draft_auto）
        lib.stbl_draft_lazy.argtypes = [ctypes.c_void_p]
        lib.stbl_draft_auto.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
                                        ctypes.c_double, ctypes.c_double]
    layerwise = os.environ.get("STBL_PREFILL_LAYERWISE", "1") not in ("", "0")  # 逐层预填充（stbl_prefill；=0 关）
    if layerwise:
        lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    has_leaf = hasattr(lib, "stbl_draft_leaf")  # 叶子（草稿头第 2 名，core/leaf.h；配方开关打开时才会挂）
    if has_leaf:
        lib.stbl_draft_leaf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.stbl_rollback_path.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.stbl_leaf_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]

    def leaf_stats():  # 叶子的累计计数（进程内）；没有叶子状态时 None
        v = (ctypes.c_double * 11)()
        if lib.stbl_leaf_stats(m, v, 11) != 11:
            return None
        return dict(zip(["rounds", "hung", "test", "kept", "ref_group", "ref_width", "notfound", "labels", "right", "T", "T0"],
                        [round(x, 4) if i >= 9 else int(x) for i, x in enumerate(v)]))

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    def step_n(toks):  # -> (logits [n][vocab], greedy next tokens)；筛选时 logits 只有第一名 [n][1]
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = np.empty((len(toks), 1 if screen else vocab), np.float32)
        check(lib.stbl_step_n(m, arr, len(toks), None if screen else ctypes.c_void_p(buf.ctypes.data), nx))
        if screen and lib.stbl_top1(m, ctypes.c_void_p(buf.ctypes.data)) != len(toks):
            sys.exit("stbl: no top logits after a screened forward")
        return buf, list(nx)

    def misses():
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(m, ctypes.byref(h), ctypes.byref(mi))
        return mi.value

    lib.stbl_prefetch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    has_io = hasattr(lib, "stbl_io_bytes")  # 常开计数（stbl.h）；旧库没有时 json 只多 pf
    if has_io:
        for f in (lib.stbl_io_bytes, lib.stbl_read_wait):
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.stbl_blocking.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    has_gs = hasattr(lib, "stbl_guess_stats")  # 猜测计数与输出头筛选分布（stbl.h）
    has_pd = hasattr(lib, "stbl_pf_disposition")  # 预读处置与并发上限挡住的次数（stbl.h）
    if has_pd:
        lib.stbl_pf_disposition.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    if has_gs:
        lib.stbl_guess_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.stbl_head_screen_stats.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p]

    def hstats(frm):  # 输出头筛选：[位置数, 中位, P90, P99, 最大, 累计位置数, 筛选前向, 退回完整头, 不一致]
        h = (ctypes.c_uint64 * 9)()
        if has_gs:
            lib.stbl_head_screen_stats(m, frm, h)
        return list(h)

    def counters():  # 累计值：pf 预读 4 项、io 读盘字节 8 类、rw 每层 [次数, 停顿, 等 ns, 停顿 ns]、blk 阻塞缺失 3 项
        pf = (ctypes.c_uint64 * 4)()
        lib.stbl_prefetch(m, pf)
        c = {"pf": list(pf)}
        if has_io:
            io, nl = (ctypes.c_uint64 * 8)(), lib.stbl_read_wait(m, None, 0)
            rw, blk = (ctypes.c_uint64 * (4 * nl))(), (ctypes.c_uint64 * 3)()
            lib.stbl_io_bytes(m, io, 8), lib.stbl_read_wait(m, rw, 4 * nl), lib.stbl_blocking(m, blk)
            c.update(io=list(io), rw=list(rw), blk=list(blk))
        if has_gs:
            gs = (ctypes.c_uint64 * 209)()
            lib.stbl_guess_stats(m, gs, 209)
            c["gs"] = list(gs)
        if has_pd:
            pd = (ctypes.c_uint64 * 10)()
            lib.stbl_pf_disposition(m, pd, 10)
            c["pd"] = list(pd)
        return c

    def hs_fields(h, h0):  # 输出头筛选：候选数分布（h0 之后的位置）、退回完整输出头的比例
        fwd, fb = h[6] - h0[6], h[7] - h0[7]
        return {"positions": h[0], "median": h[1], "p90": h[2], "p99": h[3], "max": h[4], "forwards": fwd, "fallbacks": fb,
                "fallback_rate": round(fb / fwd, 4) if fwd else None}

    def delta(a, b):
        return {k: [y - x for x, y in zip(a[k], b[k])] for k in a}

    IO = ["demand", "prefetch", "background", "draft", "rows", "prefill", "pf_used", "pf_wasted"]
    PD = ["abandoned", "promoted_demand", "promoted_background", "demoted", "issued_early", "cap_checks_beside_demand", "cap_checks_inflight",
          "dropped_next_guess", "land_gate_up_early", "land_down_early"]

    def counter_fields(d, steps, passes, pre=None):  # 解码期的差值 -> json 字段（pre：预填段的差值；None 时给每层等读盘）
        pf = d["pf"]
        st = {"pf": dict(zip(["issued", "routed_landed", "routed_reading", "cancelled"], pf))}
        if "io" in d:
            rw, blk = d["rw"], d["blk"]
            st.update(blocking=dict(zip(["miss", "taken", "reading"], blk)), blocking_per_token=round(sum(blk) / steps, 2),
                      read_wait_ms_per_token=round(sum(rw[2::4]) / 1e6 / steps, 3),
                      stall_ms_per_token=round(sum(rw[3::4]) / 1e6 / steps, 3), stalls_per_token=round(sum(rw[1::4]) / steps, 3),
                      io_mib={k: round(v / 2**20, 1) for k, v in zip(IO, d["io"])},
                      wasted_mib_per_pass=round(d["io"][7] / 2**20 / max(passes, 1), 2))
            if pre is not None:
                st["prefill_io_mib"] = round(sum(pre["io"][:6]) / 2**20, 1)
            else:  # 每层 [等读盘次数, 停顿次数, 等读盘 ms, 停顿 ms]
                st["read_wait_layers"] = [[rw[i], rw[i + 1], round(rw[i + 2] / 1e6, 1), round(rw[i + 3] / 1e6, 1)]
                                          for i in range(0, len(rw), 4)]
        if "gs" in d:
            st["guess"] = guess_fields(d["gs"])
        if "pd" in d:  # 预读处置（次数）：放弃、提升为需求读、从后台类提升、降级、早发的预读、读盘线程找活时停在预读并发上限的检查次数（需求在读时 / 在途上限；不看有没有预读在排队，不是被挡住的预读数）、被下一次猜测撤掉
            st["pf_disposition"] = dict(zip(PD, d["pd"]))
        return st

    SRC = ["router", "stall", "both", "ahead2"]
    BANDS = ["0", "1", "2", "3", "4-5", "6+"]

    def guess_fields(g):  # stbl_guess_stats 的差值 -> 覆盖率（全部层 / 停顿层）、按名次命中率、提前量、停顿期猜测晚到率与耗时
        at = lambda sd, s, b, o: g[((sd * 4 + s) * 6 + b) * 4 + o]  # noqa: E731
        out = {}
        for tag, sds in (("all", (0, 1)), ("stalled", (1,))):
            routed = {SRC[s]: sum(at(sd, s, b, o) for sd in sds for b in range(6) for o in range(3)) for s in range(4)}
            miss = sum(g[200 + sd] for sd in sds)
            need = sum(routed.values()) + miss  # 本层要读的路由专家：有预读的 + 没预读的缺失
            out[tag] = {"need": need, "miss": miss,
                        "coverage": {k: round(v / need, 4) if need else None for k, v in routed.items()},
                        "coverage_any": round(sum(routed.values()) / need, 4) if need else None,
                        "by_source": {SRC[s]: [sum(at(sd, s, b, o) for sd in sds for b in range(6)) for o in range(4)] for s in range(4)},
                        "lead_ms": {SRC[s]: round(sum(g[192 + sd * 4 + s] for sd in sds) / 1e6 / routed[SRC[s]], 3) if routed[SRC[s]] else None
                                    for s in range(4)}}
        out["hit_by_rank"] = {SRC[s]: {BANDS[b]: [sum(at(sd, s, b, o) for sd in (0, 1) for o in range(3)),
                                                  sum(at(sd, s, b, o) for sd in (0, 1) for o in range(4))] for b in range(6)} for s in range(4)}
        on, late, gpu_us, gpu_n, host_us = g[202], g[203], g[205], g[206], g[207]
        out["stall_guess"] = {"on_time": on, "late": late, "late_rate": round(late / (on + late), 4) if on + late else None,
                              "reads_issued": g[204], "gpu_ms_each": round(gpu_us / 1e3 / gpu_n, 3) if gpu_n else None,
                              "host_ms_each_on_time": round(host_us / 1e3 / on, 3) if on else None, "dropped": g[208]}
        return out

    # SUITE_REPLAY=<STBL_CONF_LOG of an earlier run>（测量用）：每轮的草稿块与验证草稿数照它来（STBL_CONF_FORCE），
    # SUITE_EXTRA=k 每轮多验 k 个草稿（不超过草稿块），但留下的 token 不超过那次的，走的轮次与那次完全相同
    ref_keep = []
    if os.environ.get("SUITE_REPLAY"):
        extra, force, blk = int(os.environ.get("SUITE_EXTRA", "0")), [], 5
        for ln in open(os.environ["SUITE_REPLAY"]):
            f = ln.split()
            if f[0] == "R":
                blk = int(f[3])
            elif f[0] == "N":
                force.append(f"{len(force)}:{min(int(f[1]) + extra, blk)}/{blk}")
            elif f[0] == "K":
                ref_keep.append(int(f[1]))
        os.environ["STBL_CONF_FORCE"] = ",".join(force)
    rnd = 0
    machine = machine_state()  # 机器状态（载入阶段，不进计时）：开机时长、开机以来测速进程数、载入前的空闲块；引擎载入末尾量读速
    os.environ.setdefault("STBL_BW_PROBE", "2")
    err = ctypes.create_string_buffer(512)
    t0 = time.time()
    m = open_model(CKPT.encode(), ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    if hasattr(lib, "stbl_bw_state"):
        bw = (ctypes.c_double * 6)()
        if lib.stbl_bw_state(ctypes.c_void_p(m), bw) == 0:
            machine.update(zip(["resident_gb", "resident_gbps", "slot_gbps"], [round(x, 2) for x in bw[3:]]))
    vocab = lib.stbl_vocab(m)
    lazy = hasattr(lib, "stbl_draft_lazy") and lib.stbl_draft_lazy(m)
    screen = hasattr(lib, "stbl_head_screen_mode") and lib.stbl_head_screen_mode(m) == 1  # STBL_HEAD_SCREEN：验证不取全量 logits
    if screen:
        lib.stbl_top1.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    def top(row):  # 每个生成 token 存前两名 logit；筛选时只有第一名（top1）
        return row[:1].copy() if screen else np.sort(np.partition(row, -2)[-2:])[::-1].copy()
    if os.environ.get("SUITE_WARM"):  # cluster support: the cache warmed from a key list (as a server's is from its manifest)
        wk = json.load(open(os.environ["SUITE_WARM"]))
        lib.stbl_cache_warm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.stbl_cache_free_slots.argtypes = [ctypes.c_void_p]
        tw, done = time.time(), 0
        keep_free = int(os.environ.get("SUITE_WARM_FREE", "1100"))  # slots left for the prefill's pool and prefetches
        for at in range(0, len(wk), 64):
            room = lib.stbl_cache_free_slots(m) - keep_free
            if room <= 0:
                break
            part = wk[at:at + min(64, room)]
            k = lib.stbl_cache_warm(m, (ctypes.c_uint64 * len(part))(*part), len(part))
            if k < 0:
                break
            done += k
        print(f"suite: cache warmed with {done} experts in {time.time() - tw:.1f}s", flush=True)
    print(f"suite: {name} loaded in {time.time() - t0:.0f}s, ctx {ctx}, {len(turns)} turns, cap {cap}", flush=True)

    fed, gens, top2, stats, pending = [], [], [], [], []
    dsum = None  # 各轮解码期计数差值之和
    for t, ids in enumerate(turns):
        feed = pending + ids
        c0 = counters()
        t0 = time.time()
        if layerwise:
            buf = np.empty((8, 1) if screen else (1, vocab), np.float32)  # 筛选时预填不要整份 logits（第一名从 stbl_top1 取）
            nx = [check(lib.stbl_prefill(m, (ctypes.c_int * len(feed))(*feed), len(feed), None if screen else ctypes.c_void_p(buf.ctypes.data)))]
        else:
            for p in range(0, len(feed), 8):
                buf, nx = step_n(feed[p:p + 8])
        pre_s = time.time() - t0
        if layerwise and screen:  # 最后一个位置的第一名在第 k 个（分层预填 k = 1；短提示走前向时是最后一块的位置数）
            k = lib.stbl_top1(m, ctypes.c_void_p(buf.ctypes.data))
            if k < 1:
                sys.exit("stbl: no top logits after a screened prefill")
            buf = buf[:k]
        fed.append(feed)
        out, tops = [nx[-1]], [top(buf[-1])]
        c1, h1 = counters(), hstats(0)
        if t == 0:
            h_run = h1
        m0, passes, t_draft, t_verify, verified = misses(), 0, 0.0, 0.0, 0
        leaves, leaves_kept = 0, 0
        n_hist, res_n, res_s, res_ss, t256, n256 = [0] * 8, 0, 0.0, 0.0, None, 0  # 验证长度分布、代价拟合残差、前 256 token
        dh0, dm0 = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh0), ctypes.byref(dm0))
        cost, draft_avg = VerifyCost(), 0.022
        plog = []  # SUITE_PASSES=1：每轮（验证草稿数, 接受数, 草稿 ms, 验证 ms, 置信度）存进 json
        t0 = time.time()
        while len(out) < cap and out[-1] not in eos_ids:
            d, conf = (ctypes.c_int * 7)(), (ctypes.c_float * 7)()  # 7: STBL_DRAFT_EXT
            ca, cs = cost.fit()  # 代价拟合残差：这一轮之前的拟合对这一轮验证秒数的预测（计时外）
            t1 = time.time()
            if nospec:
                n_d, t2 = 0, t1
            elif lazy:
                n_d = check(lib.stbl_draft_auto(m, out[-1], d, conf, *cost.fit(), draft_avg))
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            else:
                nb = check(lib.stbl_draft(m, out[-1], d, conf))  # 草稿器的块长（DSpark 5）
                t2 = time.time()
                draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
                n_d = drafts_to_verify(list(conf)[:nb], cost, draft_avg)
            ld, lt = ctypes.c_int(0), ctypes.c_int(-1)  # 这一轮挂的叶子：验证 [token, 草稿, 叶子]
            leaf = lazy and not nospec and has_leaf and lib.stbl_draft_leaf(m, ctypes.byref(ld), ctypes.byref(lt)) == 1
            if (n_s := before_stop(d, n_d, eos_ids)) < n_d or leaf and lt.value in eos_ids:  # 同 run.py：结束符起的草稿不喂，这时也不喂叶子
                n_d, leaf = n_s, False
            buf, g = step_n([out[-1]] + list(d)[:n_d] + ([lt.value] if leaf else []))
            dt = time.time() - t2
            width = n_d + 1 + leaf
            cost.add(width, dt)
            n_hist[min(n_d, 7)] += 1
            r = dt - (ca + cs * width)
            res_n, res_s, res_ss = res_n + 1, res_s + r, res_ss + r * r
            if os.environ.get("SUITE_PASSES"):
                plog.append([n_d, 0, round((t2 - t1) * 1000, 2), round((time.time() - t2) * 1000, 2), [round(x, 3) for x in conf]])
            t_draft, t_verify, verified = t_draft + t2 - t1, t_verify + time.time() - t2, verified + n_d
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            # 叶子被接受：第一处被拒正好在它的深度、主模型那里的 token 就是它；输出前 depth 个 token 再加叶子那一列的下一个
            kept = leaf and k == ld.value - 1 and g[k] == lt.value
            rows = list(range(ld.value)) + [n_d + 1] if kept else list(range(k + 1))
            gk = [g[q] for q in rows]
            leaves, leaves_kept = leaves + leaf, leaves_kept + kept
            keep = min(next((q + 1 for q in range(len(gk)) if gk[q] in eos_ids), len(gk)), cap - len(out))
            if ref_keep:  # SUITE_REPLAY
                if rnd >= len(ref_keep) or keep < ref_keep[rnd]:
                    sys.exit(f"suite: replay left its rounds at {rnd}")
                keep = ref_keep[rnd]
            rnd += 1
            if not nospec and has_leaf:  # 同 stbl_rollback；叶子被接受时把它的行挪到位，并给叶子的温度一个标签（第一处被拒的草稿与主模型的 token）
                check(lib.stbl_rollback_path(m, keep, int(kept and keep == len(gk)), k, g[k] if k < n_d else -1))
            elif not nospec:  # SUITE_NOSPEC：一个位置的前向没有要退回的
                check(lib.stbl_rollback(m, keep))  # 引擎里只留下已输出 token 之前的位置（最后一个输出 token 尚未喂入）
            passes += 1
            if plog:
                plog[-1][1] = k
            out += gk[:keep]
            tops += [top(buf[q]) for q in rows[:keep]]
            if t256 is None and len(out) - 1 >= 256:
                t256, n256 = time.time(), len(out) - 1
        dec_s = time.time() - t0
        c2, h2 = counters(), hstats(h1[5])
        dc = delta(c1, c2)
        dsum = dc if dsum is None else {k: [x + y for x, y in zip(dsum[k], dc[k])] for k in dc}
        dh, dm = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh), ctypes.byref(dm))
        steps = max(len(out) - 1, 1)
        st = {"turn": t, "prefill_tokens": len(feed), "prefill_s": round(pre_s, 3), "gen_tokens": len(out),
              "decode_s": round(dec_s, 3), "decode_tok_s": round((len(out) - 1) / dec_s, 3) if dec_s > 0 else None,
              "passes": passes, "tokens_per_pass": round((len(out) - 1) / max(passes, 1), 3),
              "drafts_verified_per_pass": round(verified / max(passes, 1), 3), "leaves": leaves, "leaves_kept": leaves_kept,
              **({"leaf_stats": leaf_stats()} if has_leaf else {}),
              "draft_ms": round(t_draft / max(passes, 1) * 1000, 1), "verify_ms": round(t_verify / max(passes, 1) * 1000, 1),
              "misses_per_token": round((misses() - m0) / steps, 2), "draft_misses_per_pass": round((dm.value - dm0.value) / max(passes, 1), 2),
              **counter_fields(dc, steps, passes, delta(c0, c1)),
              "verify_n_hist": n_hist,
              "cost_fit_resid_ms": {"rounds": res_n, "mean": round(res_s / res_n * 1e3, 3) if res_n else None,
                                    "rms": round((res_ss / res_n) ** 0.5 * 1e3, 3) if res_n else None},
              "first256_tok_s": round(n256 / (t256 - t0), 3) if t256 else None,
              "after256_tok_s": round((len(out) - 1 - n256) / (t0 + dec_s - t256), 3) if t256 and len(out) - 1 > n256 else None,
              **({"head_screen": hs_fields(h2, h1)} if has_gs else {}),
              **({"passes_log": plog} if plog else {}), "eos": out[-1] in eos_ids, "context_end": sum(map(len, fed)) + sum(len(g) - 1 for g in gens) + len(out) - 1}
        stats.append(st)
        print(f"suite: turn {t} prefill {len(feed)} tokens {pre_s:.1f}s ({len(feed) / pre_s:.1f} tok/s); "
              f"decode {len(out)} tokens {dec_s:.1f}s ({st['decode_tok_s']} tok/s), {st['tokens_per_pass']} tokens/pass, "
              f"verify {st['verify_ms']} ms, {st['misses_per_token']} misses/token, eos {st['eos']}", flush=True)
        gens.append(out)
        top2.append(np.stack(tops).astype(np.float16))
        pending = [out[-1]] + ([] if out[-1] in eos_ids else [eos])  # 最后一个输出 token 未喂；截断的一轮补 EOS 收尾
    h_end = hstats(h_run[5])  # (before close)
    lib.stbl_close(m)
    gen = sum(len(g) - 1 for g in gens)
    dec = sum(s["decode_s"] for s in stats)
    pre = sum(s["prefill_s"] for s in stats)
    res = {"name": name, "cat": spec["cat"], "lib": lib_path, "ctx": ctx, "turns": stats,
           "decode_tok_s": round(gen / dec, 3) if dec > 0 and gen > 0 else None, "gen_tokens": sum(map(len, gens)),
           "prefill_tokens": sum(map(len, fed)), "prefill_s": round(pre, 1), "decode_s": round(dec, 1),
           "prefill_tok_s": round(sum(map(len, fed)) / pre, 2) if pre > 0 else None,
           "misses_per_token": round(sum(s["misses_per_token"] * max(s["gen_tokens"] - 1, 1) for s in stats) / max(gen, 1), 2),
           "tokens_per_pass": round(gen / max(sum(s["passes"] for s in stats), 1), 3),
           **counter_fields(dsum, max(gen, 1), sum(s["passes"] for s in stats)), **({"nospec": True} if nospec else {}),
           "verify_n_hist": [sum(s["verify_n_hist"][i] for s in stats) for i in range(8)],
           **({"head_screen": hs_fields(h_end, h_run)} if has_gs else {}),
           "machine": machine}
    json.dump({"name": name, "fed_ids": fed, "gen_ids": gens, "top": "top1" if screen else "top2",
               "text": [tok.decode(g) for g in gens]}, open(f"{out_path}/{name}.ids.json", "w"), ensure_ascii=False)
    np.savez(f"{out_path}/{name}.top.npz", *top2)
    json.dump(res, open(f"{out_path}/{name}.json", "w"), indent=1)
    print(f"suite: {name} decode {res['decode_tok_s']} tok/s over {gen} tokens; prefill {res['prefill_tokens']} tokens "
          f"{pre:.0f}s ({res['prefill_tok_s']} tok/s)", flush=True)


def out_dir(out):
    os.makedirs(out, exist_ok=True)
    return out


def summary(out):
    rows = [json.load(open(f"{out}/{s['name']}.json")) for s in SUITE if os.path.exists(f"{out}/{s['name']}.json")]
    lines = ["| Sample | Category | Turns | Prefill tokens | Prefill s | Prefill tok/s | Generated tokens | Decode tok/s | Tokens/pass | Misses/token |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rate = "—" if r["decode_tok_s"] is None else f"{r['decode_tok_s']:.2f}"
        lines.append(f"| {r['name']} | {r['cat']} | {len(r['turns'])} | {r['prefill_tokens']} | {r['prefill_s']} | "
                     f"{r['prefill_tok_s']} | {r['gen_tokens']} | {rate} | {r['tokens_per_pass']} | {r['misses_per_token']} |")
    lines.append("")
    for c, label in CATS.items():
        v = [r["decode_tok_s"] for r in rows if r["cat"] == c and r["decode_tok_s"] is not None]
        if v:
            lines.append(f"{label}: {len(v)} samples, mean {sum(v) / len(v):.2f} tok/s")
    v = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None]
    lines.append(f"Combined mean ({len(v)}/{len(SUITE)} samples, one vote each): {sum(v) / max(len(v), 1):.2f} tok/s")
    none = [r["name"] for r in rows if r["decode_tok_s"] is None]
    if none:  # no token decoded after each turn's first (one token a turn, or the first was the end): no decode time to divide by
        lines.append(f"No decode rate, not in the means (no token decoded after a turn's first): {', '.join(none)}")
    return "\n".join(lines)


def main():
    global CKPT
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "build", "run", "summary"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--bench", default=BENCH)
    ap.add_argument("--lib", help="the engine library (default: the one this machine uses, stbl/backends.py; STBL_BACKEND names one)")
    ap.add_argument("--tokens", type=int, default=0, help="run: the most tokens generated a turn (default: the suite's own)")
    ap.add_argument("--model", default=CKPT, help="官方检查点目录")
    a = ap.parse_args()
    CKPT = os.path.expanduser(a.model)
    # NemoChonk-Nano (mistral_large5) hook; Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
    if a.cmd in ("build", "run") and not os.path.isfile(os.path.join(CKPT, "config.json")) and not model_registry.ckpt_native.is_native(CKPT):
        sys.exit(f"{CKPT} 里没有官方检查点（缺 config.json）：按 README「快速开始」下载，或用 --model DIR / STBL_OFFICIAL=DIR 指定")
    if a.cmd == "fetch":
        fetch(a.bench)
    elif a.cmd == "build":
        build(a.bench)
    elif a.cmd == "run":
        lib = a.lib or backends.choose(model=CKPT)
        run(out_dir(a.args[0]), a.args[1], a.bench, lib, a.tokens)
    else:
        print(summary(a.args[0]))


if __name__ == "__main__":
    main()
