// Layer-wise prefill (stbl_prefill; default, STBL_PREFILL_LAYERWISE=0 at open: off): a prompt of n positions runs layer by layer instead of
// eight positions per forward. Each layer reads its dense weights once for all positions and every routed expert the
// positions route to once (the cached ones from the expert cache, the others streamed from SSD into a pool of cache
// slots borrowed for the prefill, the next layer's likely ones read while this layer computes). Every value is computed
// with the additions of the decode kernels (ops/prefill_*.cu), so the caches, the residual stream and the logits are
// bit for bit those of feeding the same positions through stbl_step_n.
// STBL_PREFILL_MAX (default auto; 16384 where Recipe::pf_auto_default is false): positions per pass; auto takes a prompt longer than 16384 in the fewest passes whose buffers fit
// (core/pf_auto.cu), a number fixes the passes' length (each pass reads the experts again). The work buffers (about 140 KB per position of the longest pass, device memory) live in a run of contiguous
// expert cache slots borrowed for the prefill (the run whose cached experts are the least used; their experts are dropped)
// and returned afterwards, so the cache keeps its full size for decoding; the pinned host buffers are allocated for the
// prefill and freed after it. Before a prefill, the decode path's prefetches still queued are cancelled and the ones
// being read are waited for, so every expert the prefill finds cached has landed.
// STBL_PF_SUB (default 256): positions per sub-chunk of the dense part. The expert pool (1024 cache slots, at most a quarter of
// the cache): cache slots borrowed for the experts the prefill reads (the layer's own; the next layer's read ahead while
// more than `experts` slots are free); afterwards they return to the cache's least recently used end. STBL_PF_TR (default 2): rows per thread of the tree GEMM. STBL_PF_MIN (default 64):
// shorter prompts go through stbl_step_n. The experts that the last 64 positions of a pass route stay in the expert cache (as
// after feeding the prompt through the decode path, its newest positions' experts are what the generation after it is most
// likely to route). More of the experts read for the prefill stay cached, into free cache slots and slots of cold cached experts
// (decayed use count below one use at the pass's first position, so experts that decoding uses do not go): each layer takes, for
// its experts with the highest decayed use count over the pass, what the later layers will not need if they read as many experts
// per layer as the layers so far did on average, and at least an equal share of those slots (what a layer leaves goes to the later
// ones; the counts the decode path would give them: one use per 8-position forward, weighted by recency); afterwards the pass's
// experts stand in the LRU order of their last use. The pool's slots of the other experts are reused oldest first, and the experts still in
// them at the end stay cached too, with their use counts and in the same LRU order. A recipe whose Recipe::pf_sched_default is true
// (DeepSeek-V4.1, Hy4-flash) takes its slots and reads from one order and one queue instead, with no pool (core/prefill_pass.cu pf_sched).
// A pass reads ahead the next layer's experts that its router, on this layer's FFN input, puts in some position's
// top k. STBL_PF_ALL=N (default 0: off): passes of at least N positions instead read every uncached expert of the next two
// layers ahead (slower in pf9: 3823 positions 41.7 s at N = 2048, 38.9 s off; the same logits).
// STBL_PF_HB=16 (A/B only): 16 heads per sparse-attention output block instead of 8; not bit for bit with the decode path
// (pf9: the last position's logits differ), so it stays off.
// STBL_PF_LAZY (default 1; 0: all at the start): the pool takes its slots from the cache one per read that needs one.
// STBL_PF_AHEAD=N (default 512; 0: never): the read ahead only in passes of at least N positions (in shorter passes it
// reads experts that the next layer does not route and evicts cached ones; spf3: 117-turn agent session prefill -4.5%).
// STBL_PF_PAR=T (default 8; 1: one thread): the host's top-k routing of a layer's positions (and of the next layer's guess)
// on T threads, in passes of at least 256 positions (the same lists).
// STBL_PF_TIMING=1 prints a per-stage breakdown (syncs the stream).
// STBL_PF_XSUM=1 (DeepSeek-V4.1's routed experts; its recipe's default, 0: off): their GEMMs on the tensor cores as exact 32-value
// block sums (ops/prefill_xsum.cu), every output bit for bit the tree GEMM's (blocks whose inputs could make the tree round take the
// tree's arithmetic; a group whose widest item has at most 16 positions, all of it); the limbs take about 16 KB per position and 7 KB
// per pair row more of the borrowed memory. =2: both run, compared; lines per pass give the counts (and the items' sizes).
// STBL_PF_XSUM_ORDER=1: the GEMM's grid with column tiles fastest (default 0: row tiles fastest). STBL_PF_STRIDED: kernels.h.
// STBL_PF_XSUM_FP8=1 (DeepSeek-V4.1-Flash's recipe default; 0: off): STBL_PF_XSUM's GEMMs with one FP8 MMA per block of 32 in
// place of three s8 MMAs, the same flags, fallback and outputs (ops/prefill_x8.cuh).
// STBL_PF_DUMP=FILE appends the residual stream (hc x dim fp32) of every position after every layer, layer by layer.
// Included by model.cu inside its anonymous namespace (after forward()), which this file closes for PfState and reopens.

}  // namespace

#include <cuda_bf16.h>

#include <cmath>
#include <type_traits>
#include "core/prefill.h"

namespace {
#include "core/pf_fast.cu"  // STBL_PF_FAST
#include "core/prefill.cu"
#define STBL_MODEL_PART STBL_PART_PREFILL
#include "build/models.gen.cuh"
#include "core/cluster_pf.cu"  // cluster support: the prefill split with the expert worker
#include "core/prefill_pass.cu"
