// STBLarge DeepSeek-V4.1 engine, C API.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct stbl_model stbl_model;

// Open the official checkpoint directory (safetensors, config.json; the Engram layout from stbl/meta/, see safetensors.h:
// no Python needed); ctx is the maximum sequence length, expert_slots the GPU expert cache size
// (<= 0: as many as fit in MemAvailable less STBL_CACHE_HEADROOM_GIB, default 5, and at most STBL_CACHE_MAX_GIB if set).
// Returns NULL and fills err on failure. Not while another thread reads or changes the environment (getenv / setenv): the load
// sets defaults in it (CUDA_MODULE_LOADING, CUDA_DEVICE_MAX_CONNECTIONS, and a recipe's own) before it starts any thread.
stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen);
// Run one token at the next position. Writes fp32 logits when logits != NULL; returns the argmax
// token, or -1 on error (see stbl_error).
int stbl_step(stbl_model *m, int token, float *logits);
// Run n <= 8 tokens at the next n positions in one pass, bit for bit as n stbl_step calls. Writes
// [n][vocab] logits when logits != NULL and next[j] = the argmax after position j; returns 0, or -1.
int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next);
// The next n positions at once (any n): unless STBL_PREFILL_LAYERWISE=0 at open, layer by layer for n >= STBL_PF_MIN (prefill.cuh),
// bit for bit as stbl_step_n in chunks of 8; else through stbl_step_n. Writes the last position's logits when logits != NULL;
// returns the greedy token after it, or -1. Afterwards stbl_rollback has nothing to drop.
int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits);
// STBL_HEAD_SCREEN at open (0 off, 1 screening, 2 log only; default 1 with the draft head's FP8 output head, else 0). With 1, stbl_step / stbl_step_n without logits take the greedy
// tokens from the certified screening of the output head (the same tokens, bit for bit the same top logit); full logits
// (and so the top two) come with a logits buffer, from the full head.
int stbl_head_screen_mode(const stbl_model *m);
// After a screened stbl_step / stbl_step_n (no logits, STBL_HEAD_SCREEN=1): the top logit of each position [n]; returns n,
// or -1 when the last forward was not screened.
int stbl_top1(const stbl_model *m, float *out);
// After a screened stbl_step_n, before anything else runs: out[i] = token tokens[i]'s logit at position rows[i] of that forward,
// the value the full output head would give (bit for bit), at most 2 tokens a position (core/logit_at.cu); returns 0, or -1.
int stbl_logit_at(stbl_model *m, int count, const int *rows, const int *tokens, float *out);
// After a stbl_step_n of n positions, before anything else runs: for serve.py's Sampler at temperature T, top_k (0: none; at most
// 512) and key (seed, choice), row j's token taking position pos[j]: a set of tokens holding every token its pick can give, cnt[j]
// of them at tok / y / u [j * cap ...], each with its exact logit (the full head's, bit for bit) and its uniform u; on a screened
// forward without the full head unless a row has more than cap candidates (core/sample.cu). info [4]: {0 from the screen, 1 from
// the full logits, 2 the full head computed for it; entries; rows valued exactly; the most in a row}. n = 0: cap when the model
// can, else -2. Returns 0, -1 on error, -2 when it cannot (no output head). A head read from the drive (STBL_HEAD_ROWS): the
// candidates' rows read from there.
int stbl_sample_gpu(stbl_model *m, int n, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt,
                    int *tok, float *y, double *u, int *info);
// After a stbl_step_n of n positions, before anything else runs: its full output head on the device, into out [n][vocab] when
// out != NULL (for checks; stbl_sample_gpu then reads these logits). Returns 0, -1 on error, -2 when it cannot.
int stbl_sample_logits(stbl_model *m, int n, float *out);
// Keep only the first `keep` positions of the last stbl_step_n (undoes the cache writes of the rest).
int stbl_rollback(stbl_model *m, int keep);
// Start over at position 0 (the caches are rewritten as positions are fed again); a new request: the draft rule's prices and
// the draft head's online calibration go back to their priors from the load.
void stbl_reset(stbl_model *m);
// STBL_MEMGUARD (default off): carries out the running memory guard's pending shrink or growth of the expert cache (it is
// otherwise done at the start of stbl_step / stbl_step_n / stbl_prefill); for a caller's idle loop. Returns the cache slots
// that can hold an expert now; -1 with the guard off, -2 on error (see stbl_error).
int stbl_memguard_poll(stbl_model *m);
// STBL_CACHE_BANDS=1 (default off): lending memory the expert cache holds to the caller for a while (a large image's decode, a
// vision tower opened on the first image). Between two forwards, on the thread that runs them. stbl_mem_lendable: bytes a borrow
// could take now (whole bands, the coldest first, never the lowest slots a forward and the largest prefill need); 0 without the
// bands or with cluster support; -1 on error. stbl_mem_borrow: evicts the coldest bands' experts and unmaps the bands, so their
// memory is the system's at once; returns the lease (>= 1), or -1 with stbl_error saying why: too little to lend (no expert is
// evicted; queued prefetches may have been cancelled), or the driver refused unmaps (what was unmapped is mapped back or waits
// for stbl_mem_poll). stbl_mem_return: maps the lease's bands back, each while MemAvailable stays at or above max(its value at the
// borrow, moved by the engine's own unmaps since, less 64 MiB; 1 GiB): 0 all back, 1 some still wait (taken later by
// stbl_mem_poll or the next return), 2 back but some bands could be neither used nor unmapped (the cache is smaller till the
// close), -1 no such lease (nothing changes). stbl_mem_poll: takes back what waits; returns the bands still waiting.
int64_t stbl_mem_lendable(stbl_model *m);
int64_t stbl_mem_borrow(stbl_model *m, int64_t bytes);
int stbl_mem_return(stbl_model *m, int64_t lease);
int stbl_mem_poll(stbl_model *m);
// Session state (session.cuh): the sequence so far, positions 0 .. pos - 1, as bytes in host memory: the model's state list
// (DeepSeek-V4.1: Engram history, window KV rings, compressed KV and index keys, compressor state, the draft windows; 6,400
// bytes per position + about 11 MiB) and what the draft rule learned so far (its prices, the draft head's online calibration).
// stbl_state_load of a saved state (this model and engine layout, format STBLSES2 version 3, a context at least that long) goes
// on bit for bit as the saved sequence would have; stbl_rollback then has nothing to drop. A version-2 state (no rule part) loads
// with the rule at its priors, as after stbl_reset. A state of another model, layout or format (STBLSES1) is refused (-1):
// prefill the sequence again. The expert cache is not part of it and stays as it is.
size_t stbl_state_size(stbl_model *m);
// Writes the state (flushing the draft windows first); returns its size, or -1 when cap is too small or on error.
int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap);
int stbl_state_load(stbl_model *m, const void *src, size_t len);
// The next position (the sequence length).
int stbl_pos(const stbl_model *m);
// Expert cache manifest: keys (layer << 32 | expert; draft blocks after the layers) of the cached experts, the most used
// first; writes up to cap and returns the count. stbl_cache_warm reads the listed experts that are not cached into free slots
// (it never evicts) and returns how many it read (0 when the cache is full), or -1; the output does not depend on it.
int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap);
int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n);
int stbl_cache_free_slots(const stbl_model *m);
// STBL_SLOT_POOLS (default 1 when the expert groups' experts differ in size): the expert cache's pools, smallest slots first,
// five numbers each into out (up to cap / 5 pools): slot bytes, expert bytes, slots, experts cached, reads into it (misses and
// prefetches). Returns the pools (0: one slot size).
int stbl_slot_pools(const stbl_model *m, int64_t *out, int cap);
// The draft head (STBL_DSPARK=1 at open; DeepSeek-V4.1: the checkpoint's mtp.* DSpark head): the tokens drafted after `token`,
// the greedy token that follows the last position, a block of them (DSpark: dspark_block_size, 5); conf[k] is the draft
// head's confidence logit. Returns their count, or -1. ids / conf need room for 8 (kMaxPos).
int stbl_draft(stbl_model *m, int token, int *ids, float *conf);
// STBL_DRAFT_LAZY (default 1; 0 off) at open and no draft measurement on: 1, and stbl_draft_auto is the way to draft.
int stbl_draft_lazy(const stbl_model *m);
// stbl_draft with run.py's --conf auto rule (dynamic verification) decided inside (verify seconds ~ a + s * positions, draft_s seconds per draft):
// computes the drafts up to the last one worth verifying (none: no output head) and returns their count (0 .. the block);
// ids / conf past them are -1 / NaN (conf is set up to the draft that decided). STBL_CONF_DYN_VER / STBL_CONF_MARGIN (model.cu) change
// the rule; with STBL_CONF_DYN_VER the engine measures the draft's cost itself and draft_s is unused.
// STBL_DRAFT_EXT=1 (model.cu): up to the drafter's long block (DSpark: 7), so ids / conf need room for 8.
int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s);
// The verify table (core/verify_table.cu): the milliseconds of a verify forward of 1 .. 8 positions, kept in verify.json in the
// state directory (STBL_STATE_DIR, beside calib.json) per machine, checkpoint directory and library. Its slope, the seconds a
// further position adds, is STBL_VERIFY_SLOPE in the process's environment while a table is in effect: the caller's s for
// stbl_draft_auto is not below it (run.py VerifyCost). stbl_open puts a kept table in effect. This call measures it on ids (n tokens
// of real text, a new piece of it fed at every forward: 728 tokens, fewer at a context under 568), keeps it and puts it in effect;
// the sequence starts over, as after stbl_reset. Returns 1; 0 when two measurements found no slope above 0 (nothing kept, none in
// effect); -1 (stbl_error; none in effect): too little text, a context too short, a forward that failed.
int stbl_verify_table(stbl_model *m, const int *ids, int n);
// The draft head's runner-up as a leaf (core/leaf.h; a recipe's switch, e.g. STBL_QW_LEAF): 1 when the last stbl_draft_auto hung one
// for the forward at the current position, with its depth (1: the runner-up of the first draft) and token, and the caller verifies
// [token, drafts, leaf]; 0: none. Then stbl_rollback_path in place of stbl_rollback: leaf 1 when the leaf is kept (the drafts before
// it right, draft depth - 1 wrong and the main model's token there the leaf; keep = depth + 1, the leaf's own greedy token the next
// one); k the first rejected draft (the drafts verified: none) and miss the main model's token there. stbl_rollback_path without a
// leaf state is stbl_rollback.
int stbl_draft_leaf(const stbl_model *m, int *depth, int *token);
int stbl_rollback_path(stbl_model *m, int keep, int leaf, int k, int miss);
// A test's leaf: the next forward verifies nv drafts and this leaf at depth (1 hung, 0 refused, -1 no leaf state).
int stbl_leaf_test(stbl_model *m, int nv, int depth, int token);
// The leaf's counts: rounds, leaves hung (the rule's, a test's), kept, not hung by the group rule, by the width, runner-up not found,
// labels, labels right, the temperature, its prior (11 values; 0 without a leaf state).
int stbl_leaf_stats(const stbl_model *m, double *out, int n);
// STBL_DRAFT_ALT=1: the runner-up token of each of the last draft's block positions (as many as stbl_draft returned).
void stbl_draft_alt(const stbl_model *m, int *alt);
// The draft head's expert cache lookups (0 with STBL_DRAFT_RESIDENT=1); not in stbl_stats.
void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses);
int stbl_vocab(const stbl_model *m);
// Model hidden dimension (e.g. 5120 for DeepSeek-V4.1).
int stbl_dim(const stbl_model *m);
const char *stbl_error(const stbl_model *m);
void stbl_stats(const stbl_model *m, uint64_t *expert_hits, uint64_t *expert_misses);
// With STBL_BW_PROBE=2 (a measurement at the load; scripts/bench_suite.py sets it): the machine's state then, out[6] = free GiB
// in blocks below 16 MiB, of 16 MiB, of 32 MiB and more (/proc/buddyinfo); the resident weights' GB and their cold read GB/s;
// 8 random expert cache slots' cold read GB/s. Returns 0, or -1 when it was not measured.
int stbl_bw_state(const stbl_model *m, double *out);
// STBL_LOOKAHEAD counters: uncached guesses, of them routed, misses at guessed layers, of them guessed.
void stbl_lookahead(const stbl_model *m, uint64_t *out);
// STBL_DSGUESS counters, 6 per layer: draft-position guesses, of them routed, routed, stale-router
// guesses, of them routed, routed covered by either guess (verify forwards only).
void stbl_dsguess(const stbl_model *m, uint64_t *out);
// STBL_PREFETCH counters: issued, routed and landed in time, routed and still reading, cancelled.
void stbl_prefetch(const stbl_model *m, uint64_t *out);
// Always-on measurement counters, cumulative (take differences around a phase); a relaxed atomic add or a few integer
// adds each, no locks or allocations.
// Bytes the drive returned for the io_uring reader's expert reads and the row tables' reads, process-wide since the library
// loaded, kIoN = 8 values (out holds n): expert reads of the main model in the demand class; in the prefetch class
// (STBL_PREFETCH, STBL_SPEC_PF; also the pieces STBL_PF_PROMOTE moves to the demand queue); the draft head's experts read in
// the background class (STBL_DS_NOWAIT); the draft head's demand reads; row tables (Engram rows, embedding rows); every
// read inside stbl_prefill (experts and rows); then of the main model's prefetch class, the bytes of prefetches their layer
// routed (used) and of those it did not (wasted: cancelled, stopped, evicted or left unused; pieces read before a stop and
// pieces landing after count too). Bytes of a prefetch not yet decided are in neither. Reads of STBL_URING=0 and of the
// load are not counted. Returns kIoN.
int stbl_io_bytes(const stbl_model *m, uint64_t *out, int n);
// Per main layer, 4 values [layers][4] (out holds n): the MoE's waits for its expert reads (from queuing them to all in,
// trace W -> X), the stalls among them (over 50 us), the wait and stall nanoseconds. Returns the layers.
int stbl_read_wait(const stbl_model *m, uint64_t *out, int n);
// The main model's routed experts not there to compute: not cached with no prefetch (a miss), a prefetch not started
// taken as demand reads, a prefetch routed before it landed. Outside the layer-wise prefill the first two add up to
// stbl_stats' misses.
void stbl_blocking(const stbl_model *m, uint64_t *out);
// The prefetches' fates and holds, always on, cumulative; 10 values (out holds n): abandoned (STBL_PF_ABANDON), promoted to
// demand (STBL_PF_PROMOTE), promoted from the background class (STBL_DS_NOWAIT's reads its layer waits for), demoted to the
// LRU end (STBL_PF_DEMOTE), prefetch jobs issued before the layer's wait (STBL_PF_EARLY), the io_uring reader's checks for
// a piece to start that stopped at a prefetch cap (counted per check, whether or not a prefetch piece was queued; not the
// number of prefetches held): beside demand pieces (STBL_PF_WITH_DEMAND), at the in-flight cap (STBL_URING_PF); dropped by
// the next guess (STBL_PF_REFINE); then STBL_EXPERT_EARLY=2's launches (land-and-compute): an expert's gate / up before its
// last piece landed, its down as soon as the rest landed. Taken and cancelled ones are in stbl_blocking / stbl_prefetch.
// Returns 10.
int stbl_pf_disposition(const stbl_model *m, uint64_t *out, int n);
// The guesses, always on, cumulative; 209 values (out holds n), by whether the layer stalled (its read wait over 50 us; 0 no,
// 1 yes): [0, 192) its prefetches counted at its routing, [stalled][source][rank band][outcome] -- source 0 the next layer's
// router / lens guess, 1 the stall-time guess (STBL_SPEC_PF), 2 both (the stall-time guess ranked a router guess's prefetch),
// 3 the guess two layers ahead; rank band (the guess's place / positions) 0, 1, 2, 3, 4-5, 6+; outcome routed and landed,
// routed still reading, routed not started, unrouted; [192, 200) the routed ones' lead (routing time - issue time, ns)
// [stalled][source]; [200, 202) routed experts read with no prefetch [stalled]; then the stall-time guesses on time, late,
// their reads issued; their GPU time (us) and count; host time queued -> issued of the on-time ones (us); late ones dropped
// (STBL_SPEC_LATE=0). Returns 209.
int stbl_guess_stats(const stbl_model *m, uint64_t *out, int n);
// STBL_HEAD_SCREEN: the candidate counts of the screened positions from the from-th on (stbl_head_screen_stats's [5] of an
// earlier call), 9 values: positions, median, P90, P99, max; then all positions kept (stbl_prefill and stbl_dsv_prefill
// start them over past 4096: a from of before it no longer fits), and since the load screened forwards, forwards that fell back
// to the full head, mismatches (=2). Returns 9.
int stbl_head_screen_stats(const stbl_model *m, uint64_t from, uint64_t *out);
// Test hook: run Engram (if layer il has one) and block il alone at position pos, on the given residual
// stream h_in (hc*dim fp32) and incoming pre_mix (hc); writes h_out and the outgoing pre_mix. Only that
// layer's caches advance, so call it for positions 0, 1, 2, ... of one sequence. Returns 0, or -1.
// stage 0: Engram + block, 1: Engram only (h_out = stream after Engram), 2: block only,
// 3: attention only, 4: MoE only (3/4: h_in = the normed sublayer input, h_out = its output, dim floats).
int stbl_block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in,
                    float *h_out, float *pre_out, int stage);
// STBL_TIMING totals in seconds, in the order hc/norm, engram, attention, router, expert read,
// expert compute, shared expert, head; returns the number of sections.
int stbl_timing(const stbl_model *m, double *sec, int n);
// Routed expert ids of the last MoE call, top-k order; returns top-k.
int stbl_last_route(const stbl_model *m, int *ids);
// STBL_PF_FAST at run time, for every model of the process: 0 exact, 1 .. 12 fast (not bit for bit; core/pf_fast.cu lists them), < 0 no
// change. The first fast mode starts cuBLAS and allocates its arena (STBL_PF_FAST_GIB). Returns the mode in use, or -1 (stbl_error says
// why; the mode stays as it was).
int stbl_prefill_fast(stbl_model *m, int mode);
// Cluster support (core/cluster.h): a worker's cache filled from another machine's drive, and an expert worker's loop.
// STBL_CLUSTER_WORKER=ADDR:PORT at stbl_open makes a head.
int stbl_cluster_netload(stbl_model *m, const char *where, const uint64_t *keys, int n, int threads, double *stats);
int stbl_cluster_serve(stbl_model *m, const char *addr, int port);
// Stops the model's threads, prints its counters and frees its device and pinned host memory, so that the process can open it
// again or another model in that room (STBL_CLOSE_FREE=0: the memory is left to the process's end); the STBL_* variables its load
// set for itself are put back. m is invalid afterwards.
void stbl_close(stbl_model *m);

// Concurrency: sequence slots sharing the weights and the expert cache (a recipe with a batched forward: Qwen3.8-Flash-Next's 4-bit
// checkpoint with every expert resident). stbl_conc_open makes `seqs` slots (2 .. 64): slot 0 is the load's own sequence, the others
// get buffers of ctx_each positions (<= 0: the load's ctx), each starting empty as after stbl_reset; NULL on error (stbl_error).
// stbl_conc_bind makes a slot the engine's sequence: every other entry point then acts on it (pointers swapped, nothing copied).
// stbl_conc_step runs R slots' positions in one verify forward (R distinct slots, ns[i] positions each from the slot's position, at
// most 8 in all, each slot prefilled first): next[j] the greedy token after column j's position, logits [N][vocab] when not null; each
// slot's logits are bit for bit those of its own stbl_step_n. stbl_conc_draft / stbl_conc_rollback: a batched round's draft (at most cap
// drafts, no leaf) and rollback of one slot. The slots live as long as the model: stbl_close frees them with it (the handle is not
// used after).
typedef struct stbl_conc stbl_conc;
stbl_conc *stbl_conc_open(stbl_model *m, int seqs, int ctx_each);
int stbl_conc_bind(stbl_conc *c, int seq);
int stbl_conc_bound(const stbl_conc *c);
int stbl_conc_slots(const stbl_conc *c);
int stbl_conc_seq_ctx(const stbl_conc *c, int seq);
int stbl_conc_seq_pos(const stbl_conc *c, int seq);
int stbl_conc_draft(stbl_conc *c, int seq, int token, int cap, int *ids, float *conf, double a, double s, double draft_s);
int stbl_conc_step(stbl_conc *c, int R, const int *seqs, const int *ns, const int *tokens, float *logits, int *next);
int stbl_conc_rollback(stbl_conc *c, int seq, int keep);
// A slot's rows of the last batched forward it was in, right after it (before its rollback and any other forward): stbl_top1,
// stbl_logit_at and stbl_sample_gpu as after its own forward of those positions (the same values, bit for bit).
int stbl_conc_top1(stbl_conc *c, int seq, float *out);
int stbl_conc_logit_at(stbl_conc *c, int seq, int count, const int *rows, const int *tokens, float *out);
int stbl_conc_sample_gpu(stbl_conc *c, int seq, int n, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt,
                         int *tok, float *y, double *u, int *info);

// DeepSeek-V4.1 vision (pure-CUDA ViT + Aligner; cuBLAS opened lazily via dlopen, nothing linked).
// STBL_VISION: unset / auto (default): lazy-load on first stbl_dsv_encode (0 GPU memory for text-only; after the first
// image the vision tower keeps ~926 MiB of GPU memory, plus ~200 MiB transiently while each image is encoded);
// 1: load eagerly at stbl_open; 0: disable vision.
// The lazy load comes after stbl_open has sized the expert cache, so leave room for it: STBL_CACHE_RESERVE_GIB=2.5
// (run.py --image sets it unless it is already set). Without it, about 1.1 GB of the engine's host memory was
// swapped out on a 128 GB DGX Spark; with it, about 0.13 GB, as with text only; generation speed was the same.
// Returns 1 when this DeepSeek-V4.1 checkpoint has a valid vision config, bias_vl in every layer, vision is not disabled,
// and the library was built with <cublas_v2.h>; else 0.
int stbl_dsv_has_vision(const stbl_model *m);
// Encode one image's patches_f32 [n_vit_h * n_vit_w, 3 * patch_size^2] through ViT + Aligner and assemble the full
// image span [n_span, dim] BF16 (host uint16_t) using types[0..n_span-1] (0=START, 1=IMAGE, 2=NEWLINE, 3=END).
// Returns 0, or -1 on error (see stbl_error).
int stbl_dsv_encode(stbl_model *m, const float *patches_f32, int n_vit_h, int n_vit_w,
                    const int *types, int n_span, uint16_t *out_bf16);
// Prefill n positions with n_img DeepSeek-V4.1 image positions overridden: img_pos[0..n_img-1] (strictly ascending indices
// in 0..n-1) take BF16 embeddings img_embeds[k * dim .. (k+1) * dim - 1], use bias_vl for MoE routing, and mask Engram
// (DEAD history + skipped gate). When n_img == 0, behaves identically to stbl_prefill. With n_img > 0 while vision is off
// (stbl_dsv_has_vision's conditions other than the build: STBL_VISION=0, no valid vision config, a layer without bias_vl),
// returns -1 and prefills nothing. Returns the greedy token, or -1 (see stbl_error).
int stbl_dsv_prefill(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds,
                     const int *img_pos, int n_img, float *logits);

#ifdef __cplusplus
}
#endif
