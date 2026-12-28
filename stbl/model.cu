// STBLarge DeepSeek-V4.1 decode engine: the official inference/model.py forward, for one position or a
// few consecutive positions at a time (bit for bit the same), on the official safetensors checkpoint directory (its
// config.json, and the Engram layout from stbl/meta/: models/deepseek_v41/load.cu). Routed experts stay on SSD and are read into a
// GPU LRU cache, each matrix in the checkpoint's layout (its FP4 codes, then its E8M0 scales; the expert kernels decode
// that layout); Engram rows are read from the files on lookup;
// the token embedding rows are read from the file when a token is embedded (STBL_EMBED_RESIDENT=1 keeps the table on
// the GPU instead, 1.2 GiB less for the expert cache); everything else is resident on the GPU.
// STBL_VISION (DeepSeek-V4.1, default unset/auto): lazy-loads the vision tower on the first stbl_dsv_encode (0 GPU
// memory for text-only; after the first image it keeps ~926 MiB of GPU memory, plus ~200 MiB transiently while each
// image is encoded). STBL_VISION=1 loads eagerly at stbl_open; STBL_VISION=0 disables vision.
// STBL_DUMP=FILE appends the residual stream (hc x dim fp32) after every layer of every token;
// STBL_DUMP_ROUTES=FILE appends the routed expert ids (int32, top-k order) of every layer.
// STBL_DUMP_MOE=FILE appends, for every MoE layer of every forward: int32 layer, positions n, first
// position; int32 routed ids [n][top-k]; the router inputs [n][dim] as bf16 (round to nearest even).
// STBL_SPEC_LOG=FILE (for offline analysis): while a layer waits for its missing experts, runs the next layer's front half
// (Engram, hc, attention, hc, ffn norm, router) on the stream the layer gives without them (attention, shared expert
// and the cached experts' outputs), on scratch buffers, its cache writes undone; appends per forward and target
// layer: int32 layer, n, first position, the layer before's missing experts, 0, mode; float32 the cached share of
// that layer's routing weights, the relative error of its approximate sum; int32 routed ids [n][top-k]; uint8 per
// expert whether it was uncached at guess time; float32 stale-router and these scores + bias [n][experts] each.
// STBL_SPEC_CHECK=1 runs it on the exact stream after the sum instead and counts layers whose scores equal the router's.
// STBL_GUESS_LOG=FILE (for offline analysis): int32 layers, experts, top-k, then float32 every layer's bias [layers][experts];
// then per forward and layer il at its routing: int32 il, n, first position, routed ids [n][top-k]; uint8 per expert
// whether it is uncached in layer il + 1 and in il + 2 (before this layer's prefetches); float32 the stale-router scores
// of il + 1 and of il + 2 on this layer's FFN input [n][experts] each (zeros past the last layer).
// With STBL_SPEC_LOG the guess also scores layer il + 2 (its router on the guessed layer il + 1 FFN input), next to
// layer il + 2's router on layer il's FFN input, with il + 2's uncached set at guess time: records of mode 3.
// STBL_SPEC_PF=B (default 4, 0: off; STBL_URING): in a layer with missing experts, that guess runs on its own stream beside
// the missing experts, and once its scores are in (polled while the demand reads land; at the latest after the layer's sum
// is queued) the next layer's B uncached experts ranked first by it (spec_rank) are prefetched, ahead of the stale-router
// guesses, which then follow only where the guess came too late (STBL_SPEC_STALE=1: always), and the queued
// stale-router guesses it does not rank are cancelled when it comes. The demand reads are submitted before
// the guess is queued; its stream has the lowest priority. STBL_SPEC_MIN=K (default 1): only in layers with at
// least K missing experts. STBL_SPEC_WAIT=MS: only in layers whose reads to wait for (the demand pieces and the rest of
// the routed prefetches still being read, at 12.3 GB/s) take at least MS, so that the guess fits in the GPU's wait;
// STBL_SPEC_WAIT=auto (default): MS starts at 3 and is tuned online so that about 5% of the guesses come after the reads.
// STBL_SPEC_RULE=1 (default; 0: off): the guess prefetches instead every uncached expert in some position's top STBL_SPEC_TOPK
// (default 6) under it, at most STBL_SPEC_CAP (default 32) of them, whatever B is (B = 0 still turns the guess off).
// STBL_SPEC_POLL=1 (default; 0: off): the guess's scores are also polled while the layer waits for its routed prefetches still
// being read (after its demand reads are in). STBL_SPEC_LATE=0 (default 1): a guess whose scores are not in when the
// layer's sum is queued is dropped (the stream still waits for it) instead of waited for and issued.
// STBL_SPEC_HOLD=1 (default; 0: off): while a guess is running, the stale-router guesses are not issued when the reads are in;
// only the guess's prefetches follow (a dropped guess: the stale ones then). STBL_SPEC_STATS=1: at close, per reason
// the layers without a guess, their waits (W -> X), the guesses' GPU and host times.
// STBL_LOOKAHEAD=M scores the next layer's router on this layer's FFN input (the stale-router guess) and
// counts how many of its top M would have covered the next layer's expert misses (stbl_lookahead).
// STBL_LENS (default 1; 0: this layer's FFN input): the stale-router guess scores the next layer's router on a lens instead of
// this layer's FFN input: the stream after this layer's attention, read through the next layer's attention-side mHC coefficients recomputed on
// it (the next layer's FFN reads its stream with those) and the next layer's FFN norm (the fourth lens variant of an offline study). Its work
// (lens, router, scores into the pinned lens_h by layer parity) is queued after route_ev, behind its own route2_ev, and the
// host makes that guess once it needs it (when this layer's demand reads are submitted), so the layer's own routing is not
// held up.
// STBL_PREFETCH=M (default 5, 0: off) reads the uncached ones of that guess's top M into cache slots in the background, so
// the next layer finds them, with STBL_PREFETCH_THREADS (default 8) readers; reads the current layer is
// waiting for go first. Implies STBL_LOOKAHEAD >= M. STBL_PREFETCH2=M2 also reads the top M2 of the
// layer after next (its router on this layer's FFN input), queued behind the next layer's.
// STBL_DSGUESS=M scores every layer's router on the draft positions' hidden states (each layer's FFN
// norm on the draft head's output stream) and counts, at the verify forward, how its per-position top M
// covers the routed experts, next to the stale-router guess (stbl_dsguess).
// STBL_PREFETCH_VERIFY=C caps the guesses read per layer in a several-position forward (default 12, 0: all of
// them, interleaved by rank). STBL_PF_DEMOTE=1 (default; 0: off) moves a layer's unrouted prefetches that landed or are
// landing to the eviction end of the LRU once the layer has routed.
// STBL_PREDICTOR=FILE[,FILE] (an offline training script's output): learned guesses for the layer `ahead` (1 or 2) after
// this one, alpha * (stale-router score + bias) + U V x/rms(x), replace the stale-router ranking of that
// prefetch (ahead 2 needs STBL_PREFETCH2). Both prefetches order the positions' guesses by rank.
// STBL_PF_THRESH=T (with a predictor): those prefetches read instead every expert whose probability of
// being routed by some position reaches T (chosen offline), most likely first, without the caps; the
// probabilities are taken over the target layer's uncached experts only (the models trained so).
// Read timing (STBL_URING): STBL_PF_EARLY=1 (default; 0: off) queues a layer's demand reads, then issues the next layer's
// prefetches, then waits (instead of issuing them once the reads are in); STBL_PF_WITH_DEMAND=K (default 8; 0: none) lets K
// prefetch pieces be in flight while demand pieces are; background pieces (STBL_DS_NOWAIT) start only when no demand or
// prefetch piece is queued or busy, STBL_PF_BG_INFLIGHT (default 2) at a time.
// STBL_PF_ABANDON=1 (default; 0: off): at a layer's routing, its unrouted prefetches that are partly read stop (their other pieces are
// skipped, the slot is freed once the pieces being read have landed; trace K). STBL_PF_PIECE=KiB: FP4 code bytes per
// prefetch piece (default 2048), so that fewer bytes of prefetch are in flight ahead of a demand read. STBL_PF_REFINE=1
// (with STBL_PREFETCH2): at a layer's routing, the next layer's prefetches from a layer earlier that are not in its new
// guess are cancelled (not started) or, with STBL_PF_ABANDON, abandoned (partly read).
// STBL_PF_DEFER=N (STBL_URING): N more pinned stages; a prefetch piece read before its layer routes it stays in its stage
// instead of landing in the slot at once (the copy's memory traffic slows the GPU), and is copied when its layer routes
// it, while the GPU waits for reads, or when fewer than STBL_URING_DEPTH stages are free; never when its job is abandoned
// (trace C: a staged piece's copy queued, U: a staged piece dropped). STBL_PF_DEFER_FROM=R: only the guesses from place R on
// of a layer's prefetch list (by rank, the positions interleaved) are staged; the likelier first R land at once.
// STBL_PF_PROMOTE (with STBL_URING; default 1, 0: off): a prefetch still being read when its layer routes it has its pieces not
// yet started moved to the demand queue (read with the layer's demand pieces instead of after them).
// STBL_PF_ADAPT (default 0: off): prefetch value accounting by bucket = guess source (0 the next layer's router / lens guess,
// 1 the stall-time guess, 2 the router guess of the layer after next) x rank band (place in the guess list / positions: 0, 1,
// 2, 3, 4-5, 6+) x positions (one, several). At its layer's routing each guess counts as routed on time (landed), late (being
// read), taken (not started: read on demand, no cost, no gain) or unrouted, with its pieces started before the routing (useful
// early ones, or white), the white pieces still in flight then, and misses on experts evicted for its slot within 8 more
// evictions (pollution). Two prices are fitted online over the read waits, decayed: wait W -> X ~ a + beta x pieces awaited +
// gamma x white pieces in flight at the routing (beta: GPU wait one demand piece costs, the gain of a useful early piece; gamma:
// the queueing a white piece ahead of a demand read costs); a white piece's bandwidth cost is STBL_PF_BW_MS (default 0.03 ms per
// 2 MiB piece: calib_machine's expert-kernel slowdown per GB/s of read 0.0062 and of landing copy 0.0092, times the piece's GB).
// A bucket's net value = useful pieces x beta - white pieces x bandwidth cost - white pieces in flight x gamma - polluting
// misses x 9 beta (decayed sums; about 70 guesses' half-life). =1 counts only; =2 also admits a bucket's guesses only while its net
// value is positive (and its first 16 guesses, then one in 16, so that it keeps being measured). STBL_PF_OFF=c:b[:p],... (counts
// as =1) never issues those buckets (source c, rank band index b, positions p 0 one / 1 several; without p both): knock-out
// A/Bs. Counts and values per bucket at close; with STBL_TRACE, q (layer, bucket) follows each P.
// The paper's ablation (default 0: off; each only changes when reads happen, never which bytes land where): STBL_PF_NOPRIO=1
// (STBL_URING): demand pieces do not go first, pieces start in the order they were queued (the prefetch caps still apply);
// STBL_PF_KEEPQ=1: at a layer's routing, its unrouted prefetches not yet started stay queued instead of being cancelled;
// STBL_PF_NOTAKE=1 (STBL_URING): a routed prefetch not yet started stays in the prefetch queue (not taken over by the demand
// reads, not moved by STBL_PF_PROMOTE) and the layer waits for it.
// STBL_COSTLOG=FILE: after each draft, every layer's router on the draft positions' streams (each layer's
// FFN norm) gives each position's expected uncached experts, sum over layers and experts of uncached(e) *
// min(1, 6 softmax(4 (score + bias))); the verify forward that follows appends per position "position
// positions expected actual", actual = the uncached experts it routes that no earlier position does.
// STBL_DRAFT_ALT=1 also finds each draft's runner-up token on the host (stbl_draft_alt; slow, for measuring).
// STBL_HEAD_SCREEN=1 (default with the draft head's FP8 copy, which it reuses; 0: off): a forward asked for no logits gets
// its greedy tokens by certified screening: the FP8 copy of the output head (the draft's, else its own) scores every row, a per-row bound (Cauchy-Schwarz plus the fp32 rounding) keeps
// the rows that can be the top one, and only those are computed from the BF16 head in the full head's arithmetic, so the
// tokens and the top logits (stbl_top1) are the full head's bit for bit; more than kScreenCap candidates at a
// position: the full head. =2 (log only): screens next to the full head and checks them. Candidate counts at close.
// STBL_HEAD_MX6=2 (default; 0: off): STBL_HEAD_SCREEN scores every row with an MXFP6 (E2M3, E8M0 scale per 32 values) copy
// of the BF16 head made at load (517 MB for 129280 x 5120, read in place of the FP8 copy's 662 MB) and its own row bounds,
// the same certificate (stbl_head_bound_mx6), and the draft's head reads that copy too in place of an FP8 one (its MXFP4
// screen copy quantized from it, window rows and the full head in stbl_gemv_mx6_n's arithmetic on the FP8-quantized
// input), so no FP8 copy is made (STBL_DRAFT_VOCAB unused). =1: the screen only; the draft keeps its FP8 copy.
// STBL_DRAFT_LAZY=1 (default; 0: off): stbl_draft_auto takes run.py's --conf auto rule (dynamic verification) into the draft: after the blocks, draft k's confidence
// decides whether verifying it lowers the expected time per token, and only then are the output head (with the first) and
// draft k's markov step computed (stbl_draft_lazy tells the caller; off with STBL_DRAFT_ALT / _TOPK, STBL_DSGUESS, STBL_COSTLOG).
// STBL_CONF_DYN_VER (that rule's draft cost; 0: the caller's draft_s for every count): 1 (default): per count from the engine's own
// fits, the blocks (spent before the choice) plus, from one draft on, the output head and a markov step per draft; 2: the
// same costs, and the rule picks the count with the most expected tokens less the run's rate (tokens per second over the
// recent stbl_draft_auto rounds, each ending at stbl_rollback) times the expected seconds, in place of the least
// seconds per token. STBL_CONF_MARGIN=1 (default; 0: off): a draft's acceptance also from its margin (top 1 - top 2 of logits + markov
// bias, the argmax kernel's runner-up), so its markov step comes before its choice; the output head is read for the
// first draft unless even a margin of kMgGate would not verify it (an offline replay). STBL_DRAFT_VOCAB=V (with the FP8
// draft head; default 0: all rows): that rule scores its drafts over the first V vocabulary rows only (BPE ids, roughly
// by merge order), reading V / vocab of the output head.
// STBL_DS_SCREEN=1 (with the FP8 draft head and that rule; default 1: on, =0 off): the rule's output head reads an MXFP4 copy of
// the FP8 copy (half the bytes) and computes in FP8 only the rows within STBL_DS_SCREEN_C (default 0.1) times their error
// bound of the top two, so a draft and its margin are the full FP8 head's unless its pick lies outside (not a proof; the
// drafts only steer the verification); more than kScreenCap rows: the full FP8 head. =2: also checks every draft against
// the full head. Window sizes, fallbacks and (=2) disagreements at close. STBL_HEAD_DUMP=<dir>: see stbl_open.
// STBL_DRAFT_EXT=1 (default; 0: off; with STBL_DRAFT_LAZY): after a round whose 5 or more drafts were all kept (stbl_rollback), stbl_draft_auto
// drafts from a 7-position block (6 noise tokens; the head was trained on 5) and may give up to 7 drafts (ids / conf need
// room for 7); on code, drafts 6 and 7 are right 0.82 and 0.76 of the time given those before
// (measured 2026-11-10). Other rounds keep the 5-position block, whose first drafts do better on prose.
// STBL_DS_NOWAIT=mask (default 7: every block; 0: off; bit b: draft block b + 1; STBL_URING, experts in the cache): in a 5-position draft, a draft
// expert of a masked block that was not in the expert cache when the draft began is left out (its products count as zero, the
// routing weights unchanged) and read in the background class (pf_bg) instead of waited for; whether an expert counts is
// fixed by the cache at the draft's start, never by a read landing mid-draft. STBL_DS_NOWAIT_K=K (default 0: never wait): a
// block with more than K such experts waits for them as before. Drafts only steer the verification; the 7-position block
// (STBL_DRAFT_EXT) always waits. Counts per block at close.
// STBL_CONF_LOG=FILE (measuring) writes each stbl_draft_auto round as text: "R round pos block a s dc_b head dc_m score0", per
// draft looked at "k idx conf margin p tokens score", "N nv", and at its stbl_rollback "K keep seconds". STBL_CONF_FORCE=i:n,...
// (measuring) makes round i (from 0 at open) verify n drafts whatever the rule says (n <= the block); i:n/b also drafts
// round i from a b-position block (5 or 7) whatever the last round kept.
// STBL_DRAFT_EXT_LOG=FILE (measuring) appends per stbl_draft: int32 pos, token, the 5 drafts' ids and conf, then the drafts
// of a 6- and a 7-position block (more noise tokens) and of a relay (5-position block on the 5th draft, 5 positions on),
// ids and conf each (int32 / float [6], [6], [7], [7], [5], [5]), and the seconds of the four (float [4]).
// STBL_DRAFT_TOPK=FILE appends per draft (measuring, slow): int32 pos, token, then per draft position k the top 16 of
// logits + markov bias (int32 ids[16], float values[16]) and the top 64 of the logits alone (int32 ids[64], float[64]).
// STBL_EXPERT_EARLY=2 (default; 1: per expert, 0: off; STBL_URING): while a layer waits for its reads, each missing expert's gate /
// up launch (with SwiGLU) is queued as soon as their pieces have landed, its down launch once the rest have (=1: the whole expert
// once all its pieces have; a prefetch still being read: once it has landed), instead of all of them after the last read. The
// outputs land in the same moe_eo slots and are summed in top-k order as before, so the results do not change.
// STBL_TRACE=FILE writes a timeline (ms since open, event, layer, expert) at close: F forward (layer = n,
// expert = first position), R routing known (expert = n), H cached, A prefetched and landed, I prefetch
// still reading, T queued prefetch taken by the demand read, M missed, P prefetch issued, L prefetch
// landed, W GPU starts waiting for the layer's reads, X the reads are in; STBL_SPEC_PF: S the stall-time guess
// queued (expert = microseconds the host took to queue it), G its prefetches issued (expert 1 before X, 0 after);
// draft head: d start, h blocks and output head done (logits on the host), e drafts done. With STBL_URING, per
// expert piece (layer, expert): D / Q / B a demand / prefetch / background piece's reads submitted, Y / Z / b its
// codes and scales read (offline analysis). V an expert evicted from the cache, K a partly read prefetch abandoned
// (STBL_PF_ABANDON), O a missing expert's kernels queued before the layer's reads are all in (STBL_EXPERT_EARLY).
// The draft head's routed experts share the expert cache (keys: layer c.layers + block), read when a draft routes them
// and not cached; STBL_DRAFT_RESIDENT=1 keeps all 3 x 128 of them resident instead (7.2 GB less for the cache).
// STBL_READ_THREADS=N (default 4) reads the missing experts of a layer in 2 MiB pieces with N threads.
// STBL_URING=1 (default; 0: the reader threads) does every expert read (demand and prefetch) on one
// io_uring thread instead, with STBL_URING_DEPTH (default 16) pieces in flight, at most STBL_URING_PF
// (default 8) of them prefetch pieces; a queued demand piece always starts before any prefetch piece, and while demand
// pieces are in flight a prefetch piece starts only while fewer than STBL_PF_WITH_DEMAND (default 8) are busy (Read timing).
// STBL_IO_SPIN=1 (default; 0: sleeps in io_uring_enter): while a demand piece is reading, that thread polls the completion
// queue instead of sleeping (a CPU that sleeps through a demand read may sit in a deep idle state, whose wake-up delays
// the completion); 2: while any piece is reading. STBL_IO_CPU=N pins that thread to CPU N.
// STBL_ENGRAM_URING=1 (default; 0: 32 reader threads per forward) submits all of a forward's Engram row reads (codes and
// scales) in one io_uring batch at its start; each Engram layer waits only for its own rows.
// STBL_TIMING=1 syncs the stream at every section boundary and adds the wall time to per-section
// totals (stbl_timing); it slows decoding down and serializes the expert reads with the GPU work they
// otherwise overlap, so it is for measurement runs only. STBL_TIMING=2 records a CUDA event at each
// section boundary instead (no syncs) and adds the GPU-timeline time between them, per forward; time the
// GPU spends waiting for the host (expert reads, routing) lands in the section the GPU has reached.
// STBL_GRAPH=1 (default; 0: plain launches) replays the fixed-shape stretches of each layer (up to the per-position
// attention loop, and from there to the router scores and the shared expert) as CUDA graphs, captured once per layer,
// position count and buffer parity; the RoPE rows of those stretches come from the forward's first position on the
// device (d_pos). Not with STBL_TIMING or STBL_DUMP_ATTN.
// STBL_ATTN_BATCH=1 (default; 0: position by position) runs the sparse attention of all of a forward's positions in one
// launch each (scores, outputs) and then writes their window KV slots in one more, at the start of the second stretch
// (so inside its CUDA graph); the per-position loop keeps only the compressor and indexer work of the layers that have it.
// STBL_IDX_BATCH=1 (default; 0: position by position; needs STBL_ATTN_BATCH): an index source layer's loop builds every
// position's compressor rows and index keys, then the indexer scores, candidate blocks and top-k of all positions run on
// the device in one launch each (the layer-wise prefill's kernels), each query over its own (pos + 1) / ratio keys, so
// past cand_blocks * cand_block positions no forward waits for the host. STBL_IDX_SHARE=1 (default; 0: off): a forward of
// several positions scores them in one launch that reads each key once (k_pf_index_score_q; the same scores).
// STBL_IDX_CAND=1 (default; 0: off; with STBL_IDX_BATCH, and in the prefill): past that threshold the index source layers after
// the candidate layer score only the keys of the kept candidate blocks (cand_blocks * cand_block of them, not all) and
// pick among them, mapped back to keys (stbl_pf_index_cand); the picks are those of the masked full row, bit for bit.
#include <cuda.h>
#include <cuda_runtime.h>
#include "core/optlib.h"  // cuBLAS when its header is here (STBL_PF_FAST): opened at run time, never linked
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include "core/optlib_rdma.h"  // librdmacm / libibverbs when their headers are here (the two-machine modes)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/close_ledger.h"  // this unit's device and pinned host buffers, noted per model for stbl_close: core/close_ledger.cpp
#include "kernels.h"
#include "core/content_id.h"  // a checkpoint file's sha256 without reading it (the derived copies' manifests)
#include "core/head_rows.h"  // STBL_HEAD_ROWS: core/head_rows.cpp
#include "core/p7c_api.h"  // STBL_GDEC_P7: stbl/p7c.cu
#include "safetensors.h"
#include "stbl.h"
#include "core/leaf.h"  // the draft head's runner-up as a leaf of the verify forward: core/leaf.cu
#include "core/sample.h"  // sampling's candidates on the GPU: core/sample.cu
#include "core/upload_stage.h"  // the resident weights' copies into device memory: core/upload_stage.cpp
#include "core/parts.h"  // the models' parts of this compile unit (build/models.gen.cuh)
#define STBL_MODEL_PART STBL_PART_GLOBAL
#include "build/models.gen.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
struct PfState;  // core/prefill.h
struct PfAlloc;

#define CU(x) do { CUresult e_ = (x); if (e_ != CUDA_SUCCESS) throw std::runtime_error(std::string(#x) + ": driver error " + std::to_string(e_)); } while (0)

namespace {
#include "core/router.h"
#include "core/expert_store.h"
#include "core/memguard.h"
#include "core/engine_types.h"
#include "core/io_uring.h"
#include "core/ent_decl.h"
#include "core/derived_decl.h"
#include "core/gdec_decl.h"
#include "core/row_table.h"
#include "core/moe_sched.h"
#include "core/state_list.h"
#include "core/calib.h"
#include "core/drafter.h"
#include "core/draft_cal.h"
#include "core/recipe.h"
#include "core/evict_scan.h"
#define STBL_MODEL_PART STBL_PART_TYPES
#include "build/models.gen.cuh"

}  // namespace
#include "core/optlib.cu"  // the optional libraries' loader and forwarders (file scope)
#include "core/optlib_rdma.cu"
#include "core/cluster_key.h"  // cluster support: the links' pre-shared key (STBL_CLUSTER_KEY)
#include "core/engine.h"
#include "core/cluster.h"  // cluster support: the expert worker

namespace {
#include "core/slot_pools.h"  // STBL_SLOT_POOLS: the pools' state and entry points (the code: core/slot_pools.cu, last)
#define STBL_MODEL_PART STBL_PART_ACCESS
#include "build/models.gen.cuh"
#include "core/cluster.cu"
#include "core/engine_upload.cu"
#define STBL_MODEL_PART STBL_PART_UPLOAD
#include "build/models.gen.cuh"
#include "core/engine_util.cu"
#include "core/io_uring.cu"
#include "core/expert_store.cu"
#include "core/nursery.cu"
#include "core/engine_multipos.cu"
#include "core/state_list.cu"
#include "core/experimental.cu"
#define STBL_MODEL_PART STBL_PART_MOE
#include "build/models.gen.cuh"
#include "core/cluster_load.cu"  // cluster support: a worker's cache filled over RDMA
#include "core/moe_sched.cu"
#include "core/draft_moe.cu"  // a draft head's MoE layer through the core's cache (group_moe)
#define STBL_MODEL_PART STBL_PART_ATTN
#include "build/models.gen.cuh"
#include "core/row_table.cu"
#define STBL_MODEL_PART STBL_PART_ROWS
#include "build/models.gen.cuh"
#include "core/moe_guess.cu"
#define STBL_MODEL_PART STBL_PART_GUESS
#include "build/models.gen.cuh"
#include "core/spec.cu"
#include "core/moe_predictor.cu"
#define STBL_MODEL_PART STBL_PART_SPEC
#include "build/models.gen.cuh"
#include "core/head.cu"
#define STBL_MODEL_PART STBL_PART_HEAD
#include "build/models.gen.cuh"
#include "core/engine_graph.cu"
#define STBL_MODEL_PART STBL_PART_RECIPE
#include "build/models.gen.cuh"
#include "core/engine_forward.cu"
#include "core/head_screen.cu"
#include "core/engine_rollback.cu"

#include "core/registry.cu"
#include "core/knobs.cu"
#include "core/calib.cu"
#include "prefill.cuh"
#include "core/memguard.cu"
#include "core/bw_probe.cu"
#include "core/graph_warm.cu"
#include "core/engine_load.cu"
#include "core/evict_scan.cu"  // the eviction scan's contiguous copy of the LRU order: last in the unit
#include "core/pf_devtmp.cu"   // STBL_PF_DEVTMP, STBL_PF_KEYS: after it, so that the code before keeps its place
#include "core/lend.cu"        // STBL_CACHE_BANDS's leases: last, likewise
#include "core/slot_pools.cu"  // STBL_SLOT_POOLS: last, likewise
#include "core/pf_auto.cu"     // STBL_PREFILL_MAX=auto: last, likewise
#include "models/deepseek_v41/pf_reserve.cu"  // the fast prefill's BF16 attention rows in the load's room: last, likewise
#include "core/read_fail.cu"   // a call whose expert read failed: last, likewise

}  // namespace

extern "C" {
#include "core/engine_api.cu"
#include "core/lend_api.cu"

}  // extern "C"

#include "session.cuh"

// The derived expert stores (default off; core/derived_decl.h): after everything else so that the code before keeps its place
#include "core/crc32c.h"
#include "core/f12_format.h"
#include "core/ent_format.h"
#include "core/ent_rule.h"
extern "C" void stbl_ent_decode_subs(const uint8_t *piece, const void *hdr, const void *table, int sb0, int sb1, uint8_t *out,
                                     uint8_t *tmp);  // stbl/ent_decode.cpp
#include "core/gdec_api.h"  // STBL_GDEC: stbl/gdec.cu
namespace {
#include "core/derived_store.cu"
#include "core/f12_store.cu"
#include "core/ent_store.cu"
#include "core/gdec_store.cu"
}  // namespace

#include "core/kc10_reader_view.h"
namespace {
uint64_t kc11_index_bytes(const stbl_model *m) { return kc13::index_bytes(kc13::find(m)); }
void (*gdec_reader_for(const stbl_model *m))(stbl_model *) {
    return kc13::find(m) ? kc11_uring_loop : gdec_uring_loop;
}
uint64_t kc13_open_store(stbl_model *m, uint64_t fp8_slot) {
    auto &g = *m->gdec;
    const auto &s = *g.ent;
    uint64_t off[kExpSegs]{}, cap[kExpSegs]{}, slot = 0;
    if (!kc13::open(m,{s.dir,s.paths,s.dseg_at,s.dseg_bytes,s.seg_lgk,s.experts,g.p7_rows,g.p7_cs},cap,off,slot,fp8_slot)) return 0;
    std::copy_n(cap, s.dseg_at.size(), g.p7_ecap);
    for (const auto &group : m->xg) {
        if (group.resident || !group.xs || !group.xs->nseg) continue;
        auto &xs = const_cast<ExpertLayout &>(*group.xs);
        for (size_t p = 0; p < s.dseg_at.size(); ++p) {
            auto &sg = xs.seg[p];
            sg.at = sg.cs_at = xs.mat_at[sg.mat] = off[p];
        }
        xs.slot = slot;
    }
    for (auto &l : m->L) {
        if (l.kind == LayerKind::kDense) continue;
        kc13::require_store(m->p7_xop && l.xop == m->p7_of);
        l.xop = m->p7_xop;
    }
    g.p7 = true; g.p7_slot = slot; g.p7_fp8_slot = fp8_slot;
    stbl_p7c_set_on(1);
    return slot;
}
void glm_expert_gemv_10(const stbl_model *m, const std::vector<const void *> &w, const int *nc,
                        const float *const *x, float *const *y, int n, int rows, int k) {
    kc13::gemv(w.data(),nc,x,y,n,rows,k,m->st);
}
void glm_expert_batch_10(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const StblXbGlm xb{b.ne, b.q, m->c.dim, m->c.inter, b.slot, b.q0, b.cnt, xs.mat_at, p.xq, p.xi, p.yi, p.g, p.u, p.mid, glm_of(m)->pf.dout, p.eo,
                       limit, !m->cc_fd.empty()};
    const int xbm = stbl_pf_xbatch_glm(&xb, m->st, st);  // STBL_PF_XBATCH (kc10_xbatch.cu): 1 computed it; 2 compare after the existing path
    if (xbm == 1) return;
    kc13::batch({b.ne,b.q,m->c.dim,m->c.inter,b.slot,b.q0,b.cnt,xs.mat_at,p.xq,p.xi_h,p.yi,
                 p.g,p.u,p.mid,glm_of(m)->pf.dout,p.eo}, limit,m->st,st,!m->cc_fd.empty());
    if (xbm == 2) stbl_pf_xbatch_glm_check(&xb, st);
}
} // namespace

namespace kc13 {
// The native UrReq owns the job. Piece fields are sampled after dequeue and the
// job's atomic fields are borrowed until native completion or abandonment.
bool next(stbl_model *m, UrReq &out) {
    auto &r = *static_cast<::UrReq *>(out.native);
    if (!uring_next(m,r)) return false;
    const auto &p = r.pc;
    out.pc = {p.dst,p.sdst,p.shost,p.fd,p.layer,p.e,p.off,p.bytes,p.soff,p.sbytes,p.nur,p.dir,&r};
    out.left = r.left; out.dem = r.dem; out.bg = r.bg; out.counted = r.counted;
    out.fate = r.job ? &r.job->fate : nullptr;
    out.urgent = r.job ? &r.job->urgent : nullptr;
    out.job_state = r.job ? &r.job->state : nullptr;
    return true;
}
void done(stbl_model *m, const UrReq &req, bool ok) {
    auto &r = *static_cast<::UrReq *>(req.native);
    r.counted = req.counted;
    uring_done(m,r,ok);
}
void drop(stbl_model *m, const UrReq &req, int state) {
    auto &r = *static_cast<::UrReq *>(req.native);
    if (m->pf_abandon) {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (--r.job->inflight == 0 && state == 6) (r.job->nur ? m->nur_freed : m->pf_free).push_back(r.job->slot);
    }
    r = ::UrReq();
}
void count_io(stbl_model *m, const UrReq &r, uint64_t n) { io_piece(m,*static_cast<::UrReq *>(r.native),n); }
void trace(stbl_model *m, char ch, int l, int e) { trace_ev(m,ch,l,e); }
void check_piece(stbl_model *m, const Piece &p) { cache_check(m,static_cast<::UrReq *>(p.request)->pc); }
bool demand_empty(stbl_model *m) { return m->ur->demand.empty(); }
GdecOrig original(stbl_model *m, size_t i) {
    const auto &o = m->gdec->ent->orig[i];
    return {o.shard,o.w};
}
void bind_buffer(stbl_model *m, size_t i, uint8_t *&stage, cudaStream_t &st, cudaEvent_t &ev, void *&rq) {
    auto &b = m->ur->b[i];
    stage = b.stage; st = b.st; ev = b.ev; rq = &b.rq;
}
} // namespace kc13
namespace {
void kc11_uring_loop(stbl_model *m) {
    auto &g = *m->gdec;
    auto &s = *g.ent;
    auto &u = *m->ur;
    kc13::run(m,*kc13::find(m),
        {s.paths, s.fd2file, s.cpus, s.len, s.dseg_at, s.seg_nr, s.seg_lgk, s.stride, s.experts, s.stats,
         s.prio, s.items, s.ntab, s.S, s.tables, s.n_raw, s.n_bad, s.n_dec, s.n_late, s.busy_ns,
         s.hist, s.qlen, s.full_polls, s.full_polls_all, s.full_wait},
        {g.dev, g.sms, g.hold, g.mode, g.aw_max, g.bias, g.tc, g.tg1, g.tgp, g.v4, g.aw_on, g.aw_auto, g.pf,
         g.p7, g.spin_ns, g.off, g.stop, g.rt, g.r4, g.aw, g.ov, g.busy, g.th, g.mu, g.cv, g.nq,
         g.n_spin_sleep, g.n_spin_hit, g.held, g.held_max, g.cpu_busy, g.nth, g.n_p7_fail,
         g.n_p7_raw, g.n_p7_pack, g.n_p7_gpu, g.n_launched, g.n_launches, g.n_fail, g.n_late,
         g.n_want, g.sum_want, g.n_bat_untracked, g.pf_need0, g.pf_unneeded, g.n_dem_gpu,
         g.n_dem_cpu, g.n_pf_cpu, g.n_pf_gpu, g.n_bat, g.bat_gpu, g.bat_all, g.cc_n, g.rej, g.hist,
         g.h3, g.n_route, g.pf_late, g.pf_early, g.t_busy, g.t_want, g.t_ov, g.ov_unknown,
         g.ov_idle, g.ov_busy, g.ov_pen_ms, g.ov_kernel_ms, g.p7_rows, g.p7_ecap},
        {u.fd, u.depth, u.cpu, u.spin, u.nur_buf, u.fixed, u.stop, u.sq_n, u.sq_tail, u.sq_mask, u.sq_arr,
         u.cq_head, u.cq_tail, u.cq_mask, u.sqes, u.cqes, u.mu, u.cv, u.pf_busy, u.bg_busy},
        {m->direct, m->capturing, m->pf_defer, m->dio_align, m->st, m->idle_ev, m->gpu_wait, m->pf_staged,
         m->pf_unused, m->pf_idle_copied, m->nur_chunk, m->cc_fd, m->rfd, m->cc_n, m->cc_bad},
        u.b.size());
}
} // namespace

// STBL_HEAD_ROWS (core/head_rows.h; set and not 0): the load's last use of the output head's device copy is behind (the
// screen's and the draft head's copies, the screen's bounds). The checkpoint tensor holding its bytes (BF16 [vocab][dim], found
// by its shape and compared in full with the device copy) is where a forward's rows come from: =1 frees the device copy before
// the expert cache is sized from free memory; =2 keeps it and compares every result from the drive with the one from it.
namespace {
__attribute__((noinline)) void head_rows_open(stbl_model *m) {
    const char *e = getenv("STBL_HEAD_ROWS");
    const int mode = e && e[0] ? atoi(e) : 0;
    if (!mode) return;
    const Cfg &c = m->c;
    if (mode != 1 && mode != 2) throw std::runtime_error("STBL_HEAD_ROWS is 1 (on) or 2 (on, every result checked against the device copy)");
    if (!m->head_screen) throw std::runtime_error("STBL_HEAD_ROWS needs the screened output head (STBL_HEAD_SCREEN 1 or 2)");
    if (m->drafter && !m->dh.head8 && !m->dh.head6)
        throw std::runtime_error("STBL_HEAD_ROWS: the draft head reads the BF16 output head (STBL_DS_HEAD8=0)");
    const auto t0 = std::chrono::steady_clock::now();
    const size_t row = (size_t)c.dim * 2, all = (size_t)c.vocab * row, chunk = (size_t)kScreenCap * row;
    std::vector<uint8_t> first(row), h(std::min(chunk, all));
    CK(cudaMemcpy(first.data(), m->head, row, cudaMemcpyDeviceToHost));
    const StTensor *t = nullptr;
    std::string name;
    for (const auto &[nm, x] : m->f.tensors) {
        if (x.type != DT_BF16 || x.dims.size() != 2 || x.dims[0] != (uint64_t)c.dim || x.dims[1] != (uint64_t)c.vocab || x.nbytes != all ||
            memcmp(m->f.data(x), first.data(), row))
            continue;
        bool same = true;
        for (size_t o = 0; same && o < all; o += chunk) {
            const size_t len = std::min(chunk, all - o);
            CK(cudaMemcpy(h.data(), (const uint8_t *)m->head + o, len, cudaMemcpyDeviceToHost));
            same = !memcmp(h.data(), m->f.data(x) + o, len);
        }
        if (same) {
            t = &x, name = nm;
            break;
        }
    }
    if (!t) throw std::runtime_error("STBL_HEAD_ROWS: no BF16 [vocab][dim] tensor of the checkpoint holds the output head's bytes");
    const double cmp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    size_t buf = 0;
    void *vh = stbl_hr_open(mode, m->head, m->f.paths[t->shard].c_str(), t->offset, c.vocab, c.dim, kScreenCap, kMaxPos, m->st, &buf);
    if (mode == 1) {
        g_up_list.erase(std::remove_if(g_up_list.begin(), g_up_list.end(), [&](const std::pair<const void *, size_t> &u) { return u.first == m->head; }),
                        g_up_list.end());
        CK(cudaFree(m->head));
        m->head = vh;
    }
    fprintf(stderr, "stbl: STBL_HEAD_ROWS=%d: the output head's rows from %s (%s, offset %llu, %d rows of %zu bytes; the device copy "
            "compared with it in full: same, %.0f ms); device copy %s %zu bytes; buffers %zu bytes\n", mode, name.c_str(),
            m->f.paths[t->shard].c_str(), (unsigned long long)t->offset, c.vocab, row, cmp_ms, mode == 1 ? "freed" : "kept", all, buf);
}
}  // namespace

// STBL_F11 (core/f11_store.cu): last in the unit, so that the code before keeps its place
namespace {
#include "core/f11_format.h"  // (a recipe may have taken it already: once)
#include "core/f11_store.cu"
}  // namespace

// The draft head's runner-up as a leaf (core/leaf.h): its C entry points, after everything else so that the code before keeps its place
extern "C" {
#include "core/leaf_api.cu"
#include "core/logit_at.cu"  // stbl_logit_at: called by nothing in the engine
#include "core/sample_api.cu"  // stbl_sample_gpu / stbl_sample_logits (core/sample.cu): called by nothing in the engine
}  // extern "C"

// Concurrency (core/conc.cu): sequence slots and the batched verify forward, after everything else so that the code before keeps its place
namespace {
#include "core/conc_types.h"
#define STBL_MODEL_PART STBL_PART_CONC
#include "build/models.gen.cuh"
}  // namespace
#include "core/conc.cu"
#include "core/conc_rows.h"  // a batched forward's rows of one sequence (core/conc_rows.cu, a compile unit of its own)
extern "C" {
#include "core/conc_api.cu"
#define STBL_MODEL_PART STBL_PART_API
#include "build/models.gen.cuh"
}  // extern "C"

// The verify cost table, measured at a model's first run (stbl_verify_table): last, so that the code before keeps its place
#include "core/verify_table.cu"
