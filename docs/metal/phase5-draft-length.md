# MTP drafts after long prompts on the M5 Pro

**Drafts stayed faster after long prompts, so nothing disables them by length.** With prompts of about 2,600, 4,500 and 8,000 tokens, the default rule generated 12% more tokens a second than the same model without drafts. All 14 long prompts gained, from 2.4% to 31%. The loss after one long prompt in the [first comparison](phase5-draft-width.md) came from an answer of 24 tokens and did not repeat here.

[The archive](phase5-m5pro-draft-length.json) holds all 82 runs.

## What ran

Revision `8e9dbb4` on 2026-12-22, on a 48 GiB Apple M5 Pro with AC power, 5,120 expert slots and greedy decoding through the C API. Each prompt is the start of one or more files of this repository, cut at a line, followed by a task:

| Task | Files |
|---|---|
| `summary`: summarize in English | `docs/server.md`, `images.md`, `docker.md`, `doctor.md`, `README.md` |
| `zh`: explain in Chinese | `docs/server.zh-CN.md`, `images.zh-CN.md` |
| `explain`: explain code | `stbl/serve_conc.py` |
| `edit`: repeat a file with type hints | `stbl/run.py` |
| `translate`: into Chinese | `docs/nemochonk.md`, `README.md` |
| `essay`: an original essay | `docs/metal/phase5-host.md` |

The target lengths were 1,200, 2,600 and 4,500 tokens, and 8,000 for `summary` and `edit`. The actual prompts have 1,068 to 7,993 tokens. `zh` has no 1,200 version because its cut fell too far below the target. Every answer reached the limit of 256 tokens.

Each prompt was fed once with the draft layer loaded and its state was saved. Four runs then started from that state: two with the rule of `serve.py` (up to seven drafts) and two that never asked for a draft. The order was off, rule, rule, off or its reverse, alternating between prompts. Three prompts also ran twice in a model opened without the draft layer.

## Generation

Milliseconds a token without and with drafts, and the gain in tokens a second:

| Task | 1,200 | 2,600 | 4,500 | 8,000 |
|---|---:|---:|---:|---:|
| `edit` | 51.35 → 39.05, +31.5% | 50.94 → 39.76, +28.1% | 52.42 → 40.02, +31.0% | 53.81 → 46.53, +15.7% |
| `translate` | 47.58 → 40.20, +18.4% | 50.05 → 41.79, +19.8% | 48.33 → 40.87, +18.3% | |
| `summary` | 44.46 → 40.47, +9.9% | 46.52 → 39.79, +16.9% | 46.04 → 41.53, +10.9% | 45.26 → 43.68, +3.6% |
| `zh` | | 44.72 → 42.06, +6.3% | 45.55 → 42.39, +7.5% | |
| `essay` | 42.53 → 39.10, +8.8% | 44.44 → 43.35, +2.5% | 44.42 → 43.12, +3.0% | |
| `explain` | 44.46 → 43.08, +3.2% | 46.26 → 45.18, +2.4% | 45.22 → 43.98, +2.8% | |
| **All** | 46.08 → 40.38, +14.1% | 47.16 → 41.99, +12.3% | 47.00 → 41.98, +11.9% | 49.54 → 45.10, +9.8% |

The task matters more than the length. Text that repeats or translates the prompt gains the most. The gain shrinks a little with length, but the 8,000 column has only two tasks.

## The prompt costs more

Every prompt position also passes through the draft layer. At 2,600 tokens, one prefill each:

| Prompt | Without the layer | With it | Extra | Answer that repays it |
|---|---:|---:|---:|---:|
| `edit` | 80.09 s | 82.24 s | 2.15 s | about 175 tokens |
| `summary` | 73.59 s | 75.42 s | 1.84 s | about 280 tokens |
| `essay` | 69.55 s | 70.95 s | 1.40 s | about 1,200 tokens |

At this revision a short answer to a long new prompt therefore takes slightly longer in total, by up to 2 or 3%. Skipping drafts during generation would not recover this, because the layer has already seen the prompt. Having the layer loaded without asking it for drafts cost nothing measurable per token.

### Blocks of eight

The layer now takes up to eight committed positions in one submission instead of one each. This reduced the extra time on all three prompts. Revision `f3f0b95` was compared with its merge of the change, `e0c7545`, again with one prefill each:

| Prompt | Without the layer | One at a time | In blocks | Extra before | Extra now |
|---|---:|---:|---:|---:|---:|
| `edit` | 79.36 s | 82.02 s | 79.98 s | 2.67 s | 0.62 s |
| `summary` | 73.33 s | 74.64 s | 73.61 s | 1.31 s | 0.28 s |
| `essay` | 69.95 s | 70.54 s | 70.29 s | 0.59 s | 0.34 s |

The time to fold and flush the kept positions of one forward, as the mean of two runs' medians:

| Positions | One at a time | In a block |
|---:|---:|---:|
| 1 | 0.46 ms | 0.54 ms |
| 2 | 1.62 ms | 1.41 ms |
| 4 | 2.70 ms | 1.74 ms |
| 8 | 4.79 ms | 2.55 ms |

A single position keeps its old path. The two old runs took 0.39 and 0.54 ms and the two new ones 0.54 ms, so its difference is within the spread. With 256 tokens fed repeatedly, the median of the later passes was 7.03 s without the layer, 7.10 s one at a time and 7.02 s in blocks.

Logits and 64 generated tokens were equal in all three modes. The saved states of 14 sequences were equal byte for byte between old and new, except for the draft price that opening the model measures. They cover prompts of 2 to 2,588 tokens and forwards of 1, 3 and 8 positions. `test-mtp-decoder` passed on the device. There was no thermal warning and no swapout. [The archive](phase5-m5pro-draft-flush.json) holds the runs.

## The rule can stop trying

In one of the two `edit-8000` runs the rule offered no draft for 121 rounds in a row and generated at 51.53 ms a token. The other run took 41.52 ms for the same text. Ten other runs had 12 to 28 such rounds in a row. In the long streak the rule spent almost no time drafting, so it gave up before the first projection and had no new evidence to change its mind.

### Why it stays silent

Before the first draft of a round, the [rule](../../stbl/metal/engine/draft_rule.h) compares two prices. A round without a draft takes R, its flush and the verification of one position. A draft adds one step D and one more verified position S, and is right with a chance P, taken at an assumed margin of 4. The rule projects nothing unless D + S < P × R. While it projects nothing, most of this stands still:

- **D** is the dearer of two moving averages, one of first and one of later draft steps. Only a draft step updates them, so one slow step stays in the price.
- **P** comes from the acceptance fit. Only the verdict on a draft changes it, so a few wrong drafts keep it low.
- **S** is the caller's fit of the verification time over the block width. Rounds without a draft move it back towards its prior, but only at 3% a round. Earlier blocks of six to eight positions can outweigh them for more than 100 rounds.

Nothing else limits the streak. `test_rule_streak` in [test_host_decode.cpp](../../tests/metal/decode/test_host_decode.cpp) shows it with the real rule on a simulated clock. It uses the average verification times of the `edit-8000` runs above and draft steps of 10 and 7 ms:

| | Rounds | With drafts | Drafts | Longest streak |
|---|---:|---:|---:|---:|
| Slow run in the archive | 221 | 10 | 42 | 121 |
| Simulation, first two drafts confident but wrong, all later ones right | 219 | 14 | 40 | 110 |

The simulation fits the slow run but does not prove what happened in it, because its rounds are not in the archive. In the same model, one step of 0.4 s stops the drafts for the rest of an answer of 1,000 tokens.

### Trying again: `STBL_DRAFT_RETRY=1`

This setting is off by default and takes `0` or `1`. [Two sessions](#measured-on-the-m5-pro) on the M5 Pro found no streak above 37 rounds with it, against up to 138 without. With it on, the rule offers one draft after N rounds in a row without any, whatever the prices say.

- **The wait follows from the cost.** A failed retry costs D + S. N is 50 × (D + S) / R, rounded up, so that this is at most 2% of the time of the rounds before it. N is never more than 50, because a draft that costs more than a round cannot pay and its price may be stale.
- **Failures double the wait**, twice at most. If every retry fails, the retries themselves cost at most 2% of R a token, then 1%, then 0.5%. The longest streak is 50 rounds before the first retry and 200 later. With the times above (10 + 29 of 54 ms), N is 36 and a failed retry adds 1.1 ms a token, then 0.5 and 0.3 ms.
- **The bound uses the rule's own averages.** If D + S is in truth more than R, the overhead is (D + S) / 50 a token, then half and a quarter of that. Experts that a wrong draft pushes out of the cache are not in the price.
- **The bound leaves out what follows a retry.** A failed retry can replace a stale D and so open the comparison above. The rule then projects a draft in every round, and each one that it refuses at its margin costs D. In the simulation above, with one step of 0.4 s and every draft wrong at a margin of 0.5, an answer of 256 tokens took 15% longer than with the setting off, and one of 1,000 tokens 18%. Without the slow step the rule costs about the same there with the setting off.
- **The step of a retry renews both averages of D.** It counts once for every round that measured no step.
- **A retry pays if its round was faster per token than rounds without drafts.** The wait then returns to N. If the comparison above still refuses the next round, that round offers its first draft anyway, at any margin. Further drafts need their price as usual, at the margins the rule reads, which can be much larger than 4. If the draft offered anyway does not pay, it counts as the first failure.

Only the number of drafts changes. Tokens, logits and the saved sequence stay the same. The exception is a server request with [`draft_accept_ratio`](../server.md) below 1, which also accepts drafts that the model would not have chosen. Its tokens depend on the drafts offered, with or without this setting. A saved session differs only in the rule's own prices and fit, which every draft changes. With the setting off, every decision is the same as before.

| Event | Streak |
|---|---|
| The rule offers a draft by itself | Ends. The wait returns to N |
| Fixed drafts, or a forward without asking the rule, as `run.py` does near the end of the context | Not counted |
| A caller's limit of no drafts | Counted. The retry stays due |
| The caller shortens or changes the offered block before the verification | The retry failed, because there is no verdict |
| The answer is cut after the verification, by its token limit or a stop | The verdict counts in full |
| Rollback of the whole block | The retry failed |
| A new sequence or a loaded session | Starts at zero. The session format did not change |

A conversation that is loaded for each answer and always stops before N rounds therefore never reaches a retry.

Two alternatives were rejected after a simulation with the same times, which is not in the repository. Limiting each step to three times the average handles a slow step, but not a low P. Letting D and P fade towards their starting values in every silent round, as `STBL_DRAFT_FORGET` does on CUDA, resumed soonest. It has no back-off, and where every draft was wrong it took 24% longer than the current rule, against 0.3% with the retry.

### Measured on the M5 Pro

Two sessions used 5,120 slots and one cold process per setting and pass. The [first](phase5-m5pro-draft-retry.json) answered three archived prompts with the setting 0, 1, 1, 0, the [second](phase5-m5pro-draft-retry-full.json) five prompts with 0, 1, 1, 0, 1, 0, 0, 1. The records name the builds that were measured, `ca96eef` and `c8329b7`. Neither is in this history. Their engine source is that of `b793a09` apart from a comment. All answers to a prompt had the same tokens. The first process of the second session, with the setting off, recorded 45,402 compressions and 4 pageouts. The other eleven recorded neither.

| Prompt | Answers a setting | ms a token, off: mean (range) | ms a token, on: mean (range) | Change | Longest streak, off | Longest streak, on |
|---|---:|---:|---:|---:|---:|---:|
| `edit-8000` | 6 | 49.05 (44.50 to 53.00) | 45.64 (44.11 to 48.65) | **-6.9%** | 138 | 37 |
| `edit-2600` | 6 | 43.89 (41.84 to 48.28) | 42.93 (41.79 to 43.74) | -2.2% | 52 | 37 |
| `summary-8000` | 4 | 45.68 (44.65 to 47.21) | 45.21 (45.02 to 45.51) | -1.0% | 7 | 7 |
| `explain-2600` | 4 | 48.51 (47.99 to 49.02) | 48.35 (47.77 to 48.98) | -0.3% | 24 | 28 |
| `essay-2600` | 6 | 45.38 (45.29 to 45.49) | 45.64 (44.96 to 47.01) | +0.6% | 35 | 35 |

- **No slow answer occurred with the setting.** Without it, three of the six `edit-8000` answers had a streak of 124 to 138 rounds and took 52.8 to 53.0 ms a token. The other three ended their longest streak after 28 to 58 rounds and average 45.20 ms, no more than the six with the setting. All six began alike, with a block of seven drafts in the third round and none for at least 28 rounds after it. In the first session that block kept one draft. With the setting, four of the six have a block that can be a retry after 33 to 35 rounds, and two ended their streaks without one. No answer to any prompt had more than 37 rounds without a draft. The limit on the streak holds by design, but the change in time rests on few answers. If slow answers were equally likely with both settings, all three would fall on the side without it in one of eleven cases.
- **The other answers did not change measurably.** The gain of `edit-2600` is one answer without the setting, which took 48.28 ms and had the streak of 52 rounds. The other five average 43.01 ms. The means of `summary-8000` and `explain-2600` differ by less than the answers of one setting do. Without the flagged process they are equal within 0.1%.
- **`essay-2600` was 0.6% slower, 1.1% in the second session.** That is more than the range without the setting and less than the range with it. A retry offers exactly one draft after a streak. The two slowest answers, 47.01 and 45.84 ms, have no such block after more than 12 rounds without a draft, so they very likely contain no retry. A wait of 12 rounds needs D + S below 24% of R, while each draft added about 30 ms to a verification of about 43 ms in this prompt's twelve answers. The two answers with such a block, after 26 and 29 rounds, took 45.30 and 45.38 ms, within the range without the setting. So retries do not explain the difference. What does was not measured.

Retries are not logged. In the 26 answers with the setting on, eleven blocks of one draft follow more than 12 rounds without any. The 26 answers without it have one such block, so not each of the eleven must be a retry. The five prompts come from this repository's files, with one greedy answer of 257 tokens each. Text on which every retry fails was not measured. Its costs above are a calculation and a simulation.

### Measuring it

Run this from a clean checkout on the Mac, with the engine installed, AC power and a quiet machine as in [the draft checks](phase5-suite.md#run-on-apple-silicon). Set `CKPT` to the checkpoint. The first command rebuilds five prompts of the archive, including `edit-8000`, and checks their lengths.

```sh
export OUT=$(mktemp -d)
mkdir "$OUT/inputs"
python3 -B - "$CKPT" "$OUT/inputs" <<'PY'
import json, pathlib, subprocess, sys
sys.path.insert(0, "stbl")
import model_registry, run
ckpt = run.use_model(sys.argv[1])
fmt, tok = model_registry.Format(ckpt), run.Tok(ckpt)
EDIT = "Rewrite the file above with type hints on every function. Output the complete file from its first line in one code block, with everything else unchanged."
TASKS = {
    "edit-2600": (["stbl/run.py"], EDIT),
    "edit-8000": (["stbl/run.py"], EDIT),
    "summary-8000": (["docs/server.md", "docs/images.md", "docs/docker.md", "docs/doctor.md", "README.md"],
                     "Write a detailed summary of the documentation above, section by section, in at least 600 words of plain prose."),
    "explain-2600": (["stbl/serve_conc.py"], "Explain how the code above works to a new maintainer. Cover its main classes and functions and how they interact, in at least 600 words."),
    "essay-2600": (["docs/metal/phase5-host.md"], "Using the notes above only as background, write an original essay of at least 600 words on how engineers decide when a performance optimization is worth keeping."),
}
archive = {r[0]: r[3] for r in json.load(open("docs/metal/phase5-m5pro-draft-length.json"))["runs"]}
for name, (files, ask) in TASKS.items():
    text = "\n\n".join(subprocess.check_output(["git", "show", "8e9dbb4:" + f], encoding="utf-8") for f in files)
    lines, low = text.splitlines(keepends=True), 1
    def ids(n):
        return fmt.encode_ids([{"role": "user", "content": "".join(lines[:n]) + "\n\n---\n\n" + ask}], "chat", tok)
    high = len(lines)
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if len(ids(mid)) <= int(name.split("-")[1]) else (low, mid - 1)
    prompt = [int(t) for t in ids(low)]
    assert len(prompt) == archive[name], (name, len(prompt))
    spec = dict(name=name, cat="long-in", tokens=257, turns=[dict(ids=prompt, text="")])
    pathlib.Path(sys.argv[2], name + ".json").write_text(json.dumps(spec))
PY
```

Each process then answers the five prompts with one setting, through [bench_suite.py](../../scripts/bench_suite.py) and an empty expert cache for each. The settings run in both orders. The fixed prior lets an answer start from the verification fit of the one before it, as in the slow run and in a server. By the archived prompt times, the eight processes take almost two hours, nearly all of it for the prompts.

```sh
export STBL_BACKEND=metal STBL_VPRIOR_AS=0.0163,0.0061 SUITE_PASSES=1
n=0
for retry in 0 1 1 0 1 0 0 1; do
    STBL_DRAFT_RETRY=$retry caffeinate -dims python3 -B - "$CKPT" "$OUT" "$OUT/$n-$retry" <<'PY'
import pathlib, sys
sys.path[:0] = ["scripts", "stbl"]
import bench_suite
bench_suite.CKPT, bench, out = sys.argv[1:]
pathlib.Path(out).mkdir()
lib = bench_suite.backends.choose(model=bench_suite.CKPT)
for name in ("edit-2600", "edit-8000", "summary-8000", "explain-2600", "essay-2600"):
    bench_suite.run(out, name, bench, lib)
PY
    n=$((n + 1))
done
```

The last command requires equal tokens in all runs of a prompt and lists the time a token and the longest streak:

```sh
python3 -B - "$OUT" <<'PY'
import json, pathlib, sys
runs = sorted(pathlib.Path(sys.argv[1]).glob("[0-9]-[01]"))
for path in sorted(runs[0].glob("*.ids.json")):
    name = path.name[:-len(".ids.json")]
    assert len({(run / path.name).read_bytes() for run in runs}) == 1, name
    for run in runs:
        turn = json.loads((run / (name + ".json")).read_text())["turns"][0]
        longest = streak = 0
        for drafts, *_ in turn["passes_log"]:
            streak = 0 if drafts else streak + 1
            longest = max(longest, streak)
        ms = 1000 * turn["decode_s"] / (turn["gen_tokens"] - 1)
        print(f"{name} retry {run.name[-1]}: {ms:.2f} ms a token, {turn['passes']} rounds, longest streak {longest}")
PY
```

The setting is worth turning on only if it shortens the long streaks and no prompt gets slower by more than the spread between equal runs.

## Decision

Before the run, drafts were to be disabled past 2,051 positions if the default rule was slower there overall and on most tasks. It was faster on all of them. The defaults stay as they are.

Feeding prompt positions to the draft layer [in blocks](#blocks-of-eight) has since removed most of the extra prompt time. The rule can now [try a draft again](#trying-again-stbl_draft_retry1) after a long streak without one. It shortens the longest streaks and is still off by default.

## Checks and limits

- Tokens and logits were equal in every run of a prompt, with drafts, without them and without the layer.
- No thermal or performance warning. Swap stayed at 860.81 MB with no swapouts. The compressor went from 49,012 to 59,969 pages.
- One greedy answer for each prompt, all from this repository's files. Sampling, concurrent requests, longer answers and prompts past 8,000 tokens were not measured.
- The prefill comparison has one sample for each entry.
- The rounds behind each run are not in the archive. It keeps the SHA-256 of that file.
