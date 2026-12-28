// STBL_PF_FAST, the layer-wise prefill's dense linears through cuBLAS GEMMs on the tensor
// cores. NOT bit for bit the decode path: the terms of each sum are the same values, added in another order.
// prefill.cuh includes it before core/prefill.cu, inside the anonymous namespace.
//
// STBL_PF_FAST=1: the FP8 linears (e4m3 weights with a power-of-two scale per 32 x 32 block; their inputs are FP8-quantized
// by the model's own rule before the product). Both operands are exact in BF16, so the GEMM (BF16 in, FP32 accumulation and
// output) multiplies the same numbers as the exact kernels and differs only in the order of the additions.
// STBL_PF_FAST=2: also the BF16 / F32 linears, as an FP32 GEMM on the weights widened to F32 (exact) and the F32 inputs.
// STBL_PF_FAST=3: as 2, but a matrix of BF16 values (BF16, wv12, F11) goes in as BF16 (not widened: a BF16 matrix is used where it
// is, a wv12 / F11 one decoded to BF16 in the arena) and its inputs rounded to BF16, a BF16 GEMM with FP32 accumulation. The same
// numbers as 2's where the inputs hold BF16 values; STBL_PF_FAST_XCHECK=1 gives, for each product, how many do not.
// STBL_PF_FAST=4: as 3, and the parts a recipe moves onto the tensor cores (pff_part: kPfpAttn the attention, DeepSeek-V4.1
// ops/pf_tc.cu, Hy4 models/hy_v4_flash/prefill_tc.cu, the Qwen recipe models/qwen4_exp/prefill_tc.cu; kPfpExperts the routed experts): BF16
// MMAs or GEMMs with FP32 accumulation.
// STBL_PF_FAST=5 .. 12: each the one before and one part more: 5 DeepSeek-V4.1's mHC mixes' hc_fn product (F32 weights, as they are)
// as a strict FP32 GEMM, 6 its indexer's q . k on FP4 MMAs (4; i: on BF16 MMAs over the lists of candidate keys), 7 its FP8 linears on
// block-scaled FP8 MMAs over the whole pass (n: the weights' codes and scales as they are, the products of mode 1's added in another
// order; with STBL_PF_SUB not set, sub-chunks of kPfSub7 positions), 8 the mixes' hc_fn product and sum of squares folded into the
// pass over the stream (f: FP32, another order;
// ops/pf_hcfold.cu), 9 the attention as an online softmax (o), 10 every model's layer router as a GEMM (b: BF16, FP32 on an F32 router),
// 11 the routed experts cut to the ones the pass reads anyway (1), 12 the prefill's index picks cut to a top 256 (3).
// Every mode, 0 too, also takes the parts that change no output bit of the mode (p from 1, k and c with a, u, w, e, y, h, j, t, l, r, s, P, S,
// B, R, Q, H, W, D, J, T, C, X, K, G, U, A, E, N, Y, L: kPfEng; each acts where what it sits on is on, so mode 0 runs u, w, e, y, l, H, U and C,
// and E starts at mode 7, N and Y at 8, L at 9). C in modes 0 to 10 is for a request that fills the expert cache (core/prefill_pass.cu
// pf_cone_full). No mode takes Z by itself: by its letter (STBL_PF_PARTS, from mode 3), or in every mode by STBL_PF_CED=1 or 2 (0: off, its
// letter or not).
// STBL_PF_PARTS=<letters> (with STBL_PF_FAST 3 or more): exactly these parts on top of mode 3's dense linears, whatever the mode;
// STBL_PF_PLAIN=<letters>: the mode's (or STBL_PF_PARTS's) parts less these (to take one apart).
// The parts 1 and 3 change which terms the output has, not only their precision or order: 1 the routed experts of every MoE model
// (core/prefill_pass.cu pf_route_less: a position keeps its top 2 and its later ones that some position's top 2 holds, a layer's key rows --
// the request's last kPfKeyRows positions and the context's first kPfKeyRows -- all their routed experts and every row the ones those hold,
// so the pass reads no other expert; a row's kept experts weighted as it routes them, the left-out ones' weight dropped), 3 DeepSeek-V4.1's
// index picks of the prefill's attention cut to the top 256 (kPfTopPicks). A model without the part says so once.
// A layer's converted weights live in an arena (STBL_PF_FAST_GIB, default 2) that is emptied at each layer; a linear that does not
// fit takes the exact kernels. Modes 1 .. 6: a pass of fewer than 32 positions (the last pass of a long prompt) takes the exact
// kernels for its dense linears (said once); from 7 every length takes the mode. Prompts of fewer than STBL_PF_MIN positions, and
// every decoded token, run the decode path in every mode.

// pff_part's bits (STBL_PF_PARTS's letters, kPfLetters[i] the letter of bit i).
enum : uint64_t {
    kPfpAttn = 1u,      // a: the attention on the tensor cores
    kPfpExperts = 2u,   // x: the routed experts on the tensor cores
    kPfpMhc = 4u,       // m: the mHC mixes' hc_fn product as a strict FP32 GEMM
    kPfpAhead = 8u,     // p: the next layer's router (what to read ahead, not in the output) as a GEMM
    kPfpIndex = 16u,    // i: the indexer's q . k on BF16 MMAs (its roundings and choices as before)
    kPfpKv16 = 32u,     // k: the attention reads BF16 copies of its rows, which hold BF16 values (with a; a's bits)
    kPfpFp8n = 64u,     // n: the FP8 linears on block-scaled FP8 MMAs, without their BF16 copies (the products of mode 1's)
    kPfpAttn32 = 128u,  // c: the attention of k with its scores kept on the chip (with a; k's bits; ops/pf_attn32.cu)
    kPfpAttnOn = 256u,  // o: the attention as an online softmax over steps of 32 rows (with a; ops/pf_attn32.cu)
    kPfpFold = 512u,    // f: the mHC mixes' hc_fn product and sum of squares in the pass over the stream (ops/pf_hcfold.cu; over m)
    kPfpRouter = 1024u, // b: the layer's router as a GEMM (pff_router_gemm: BF16, or FP32 on an F32 router; its choices can change)
    kPfpFuse = 2048u,   // u: fewer passes over the residual stream (pf_fuse.cu; every bit of the parts it sits on)
    kPfpWin2 = 4096u,   // w: the exact attention's scores two queries a block (pf_scores3.cu; every bit of stbl_pf_sparse_attn)
    kPfpEngram = 8192u, // e: each distinct Engram row of a pass read once (pff_row_batch_dedup; the same bytes)
    kPfpEmbRows = 16384u,  // y: the pass's embedding rows read from the drive on several threads (pff_emb_rows; the same bytes)
    kPfpOutCodes = 32768u, // h: with n, the attention output's inverse RoPE, FP8 quantization and wo_a's input codes in one pass (pff_h_begin)
    kPfpEnc1 = 65536u,     // j: with n, one input encoding for two FP8 linears on the same input (wq_a and wkv, w1 and w3; pff_again)
    kPfpFoldHb = 131072u,  // t: with f, the FFN side's fold writes hb too (pff_hc_fold_hb; pf_hbfold.cu)
    kPfpLast = 262144u,    // l: the last layer's sub-chunks before the one holding the pass's last position take only what the state needs
    kPfpXr = 524288u,      // r: with x, the routed experts' E2M1 weights through ldmatrix into the mixed MMA (kernels_pftcx2.cu; every bit of x's)
    kPfpXs = 1048576u,     // s: with x, the routed experts' tiles by width, only the non-empty ones (kernels_pftcx2.cu; every bit of x's)
    kPfpHbPiece = 2097152u,   // P: with STBL_PF_PIECE, a piece's stream from hb right before its mixes, not the sub-chunk's ahead of them (the same values)
    kPfpOnStaged = 4194304u,  // S: with o, its rows staged once a block for both products (pf_attn32s.cu; every bit of o's)
    // (bit 23: no part, '-' in kPfLetters, so that the later letters keep their bits)
    kPfpStream16 = (uint64_t)1 << 24,  // B: with f, t and u, the FFN side's stream in BF16 only: its fold writes hb alone, its norm reads hb (pf_hbin.cu)
    kPfpIn16 = (uint64_t)1 << 25,      // R: with f and u, a layer's input read from hb, not copied into FP32: the folds and the attention side's norm read BF16
                                       // (pf_hbin.cu; the attention side's fold keeps a BF16 copy that the FFN side's reads)
    kPfpEncQ = (uint64_t)1 << 26,      // Q: with n, wq_b's, wo_b's and the shared expert's w2's inputs quantized straight into their codes (stbl_pf_rq_codes)
    kPfpHostTop = (uint64_t)1 << 27,   // H: each sub-chunk's routing top k on a host thread while the GPU runs on (core/prefill_pass.cu; the same lists)
    kPfpMx8w = (uint64_t)1 << 28,      // W: with n, the FP8 linears through kernels_pfmx8w.cu where it takes the shape (every bit of n's)
    kPfpOea = (uint64_t)1 << 29,       // 1: each position's top k0 routed experts, and of its later ones those some position's top k0 or a key row holds (pff_k0; changes the output)
    kPfpTop = (uint64_t)1 << 30,       // 3: the index picks of the prefill's attention cut to the top 256 (pff_ktop; DeepSeek-V4.1; changes the output)
    kPfpW16 = (uint64_t)1 << 31,       // D: with W, wq_b's, wo_a's and the shared expert's w1 and w3 outputs in BF16, read by BF16 readers (kernels_pfw16.cu;
                                       // every bit of W's)
    kPfpX16 = (uint64_t)1 << 32,       // J: from mode 3, one BF16 conversion of an input for the BF16 linears a recipe runs on it one after another
                                       // (pff_x16_keep; the same BF16 values)
    kPfpMx8d = (uint64_t)1 << 33,      // T: with W, W's GEMMs through kernels_pfmx8d.cu where it takes the shape (every bit of W's)
    kPfpCone = (uint64_t)1 << 34,      // C: each layer only the rows a later layer, the state or the heads read (Recipe::pf_cone; core/prefill_pass.cu
                                       // pf_cone_plan; every bit of the needed rows, whole sub-chunks as without it; a sub-chunk run only for its window rows
                                       // through Recipe::pf_split_ctx where the recipe has one); without 1 and Z only on a request that fills the cache (pf_cone_full)
    kPfpKxr = (uint64_t)1 << 35,       // X: with x, the routed experts on a persistent tensor-copy kernel (DeepSeek-V4.1 kernels_pfkxr.cu, every bit of x's),
                                       // the shared expert on their input codes, no host sync before each group (pff_x_*)
    kPfpCed = (uint64_t)1 << 36,       // Z: the layers the recipe truncates (Recipe::pf_trunc) only on a request's last rows, their windows from the first
                                       // of them (core/prefill_pass.cu pf_ced_mode; changes the output; by its letter only, or STBL_PF_CED)
    kPfpAttn2 = (uint64_t)1 << 37,     // K: with D, D's attention through kernels_pfattn2.cu: q and the picks fetched in one batch, PV's B by ldmatrix .trans, the
                                       // next stages issued early, and with h the output in BF16 for h's codes (every bit of D's and h's)
    kPfpFold2 = (uint64_t)1 << 38,     // G: with f, the folds through pf_fold2.cu: the weights in registers, the inputs staged, the sums reduced together, fin
                                       // and the mixes in one kernel (every bit of f's, B's and R's)
    kPfpSumBack = (uint64_t)1 << 39,   // U: with u, the routed experts' sum with the shared FFN in pf_back's pass over hb (pf_fold2.cu stbl_pf_sum_back;
                                       // every bit of u's)
    kPfpAttn3 = (uint64_t)1 << 40,     // A: with K and h, K's attention with the BF16 output through kernels_pfattn3.cu: QK by ldmatrix over 512 dims
                                       // unrolled, the two halves of the heads' softmax behind named barriers (every bit of K's)
    kPfpEncPass = (uint64_t)1 << 41,   // E: with b and p, the layer's router and the read-ahead router on one BF16 conversion of their input
                                       // (pff_x16_keep; Recipe::pf_routers_x16); with D and Q, the shared expert's SwiGLU, and with T wo_a's output, straight into
                                       // the next linear's input codes (every bit the same)
    kPfpIdx4 = (uint64_t)1 << 42,      // 4: with i, the indexer's scores on block-scaled FP4 MMAs (DeepSeek-V4.1 kernels_pfidx4.cu; i's bits while a dot
                                       // product's additions are exact)
    kPfpNoT0 = (uint64_t)1 << 43,      // N: with B / R, their norm without hc_pre's own output, which nothing reads (pf_resid3.cu stbl_pf_pre_norm16n; every bit)
    kPfpPostNext = (uint64_t)1 << 44,  // Y: with G, R and U, pf_back's pass over hb left to the next layer's attention side's fold (pf_resid3.cu
                                       // stbl_pf_fold2_post), whole sub-chunks only, else run before their first reader (every bit)
    kPfpAttnEnc = (uint64_t)1 << 45,   // L: with A, its end writes h's codes, no pass over the output (kernels_pfattn4.cu; every bit)
};
constexpr char kPfLetters[] = "axmpikncofbuweyhjtlrsPS-BRQHW13DJTCXZKGUAE4NYL";
// The parts that change no output bit of what they sit on: in every mode, 0 too (when C acts: core/prefill_pass.cu
// pf_cone_full; STBL_PF_PLAIN takes any of them away).
constexpr uint64_t kPfEng = kPfpFuse | kPfpWin2 | kPfpEngram | kPfpEmbRows | kPfpOutCodes | kPfpEnc1 | kPfpFoldHb | kPfpLast | kPfpXr | kPfpXs | kPfpHbPiece |
                           kPfpOnStaged | kPfpStream16 | kPfpIn16 | kPfpEncQ | kPfpHostTop | kPfpMx8w | kPfpW16 | kPfpX16 | kPfpMx8d | kPfpCone | kPfpKxr |
                           kPfpAttn2 | kPfpFold2 | kPfpSumBack | kPfpAttn3 | kPfpEncPass | kPfpNoT0 | kPfpPostNext | kPfpAttnEnc;
constexpr int kPfModeMax = 12;
constexpr int kPfSub7 = 2048;  // the sub-chunk of mode 7 and up when STBL_PF_SUB is not set (core/engine_load.cu)

// A part letter string's bits (what: the variable's name, for the message).
uint64_t pff_letters(const char *what, const char *e) {
    uint64_t b = 0;
    for (const char *c = e; *c; c++) {
        const char *at = strchr(kPfLetters, *c);
        if (!at || *c == '-')
            throw std::runtime_error(std::string(what) + "=" + e + ": '" + *c + "' is not a part (a attention, x routed experts, m mHC mixes, "
                                     "p read-ahead router, i indexer, k BF16 rows, n FP8 linears, c attention scores on the chip, o online "
                                     "attention, f mHC mixes in the stream's pass, b the layer's router as a GEMM, u fewer passes over the stream, "
                                     "w exact attention scores two queries a block, e each Engram row read once, y embedding rows read on threads, "
                                     "h attention output codes straight to wo_a, j one input encoding for two linears, t the fold writes hb, l the "
                                     "last layer's rows the output needs, r the routed experts' E2M1 through ldmatrix, s their tiles by width, P a piece's stream from "
                                     "hb right before its mixes, S o's rows staged once a block, B the FFN side's stream in BF16 only, "
                                     "R a layer's input read from hb, Q inputs quantized straight into their codes, H the routing on a host thread, "
                                     "W the FP8 linears through kernels_pfmx8w.cu, 1 each position's top k0 experts and the later ones the pass reads "
                                     "anyway, 3 the index picks cut to the top 256, D W's outputs in BF16 where their readers take BF16, "
                                     "J one BF16 conversion of an input for several BF16 linears, T W's GEMMs through kernels_pfmx8d.cu, "
                                     "C each layer only the rows later layers read, X the routed experts on a persistent tensor-copy kernel, "
                                     "Z the truncated layers only on a request's last rows, "
                                     "K D's attention through kernels_pfattn2.cu, G the folds through pf_fold2.cu, U the experts' sum in pf_back's pass, "
                                     "A K's attention through kernels_pfattn3.cu, E one conversion for the two routers and the SwiGLU into w2's codes, "
                                     "4 the indexer's scores on FP4 MMAs, N B's and R's norm without the output nothing reads, "
                                     "Y the experts' sum and hc_post in the next layer's first fold, L h's codes at A's end)");
        b |= (uint64_t)1 << (at - kPfLetters);
    }
    return b;
}

// STBL_PF_PARTS: its bits, -1 when not set; a letter that is not a part is refused, k without a too.
int64_t pff_parts_env() {
    const char *e = getenv("STBL_PF_PARTS");
    if (!e || !e[0]) return -1;
    const uint64_t b = pff_letters("STBL_PF_PARTS", e);
    if ((b & (kPfpKv16 | kPfpAttn32 | kPfpAttnOn)) && !(b & kPfpAttn))
        throw std::runtime_error(std::string("STBL_PF_PARTS=") + e + ": k, c and o change a's kernel");
    return (int64_t)b;
}
// STBL_PF_PLAIN: the parts it takes away (0 when not set).
uint64_t pff_plain_env() {
    const char *e = getenv("STBL_PF_PLAIN");
    return e && e[0] ? pff_letters("STBL_PF_PLAIN", e) : (uint64_t)0;
}

// STBL_PF_PARTS e: row_batch_read (core/row_table.cu) with each distinct row of a group read once: the first item to ask for a row reads it
// as row_batch_read does, a later one copies its bytes from that item's stage once that row is in (the same bytes, so the same stream).
// The owners are taken under 64 locks by row; an owner reads its row right after taking it and marks it in (ready, per item and row),
// without waiting for anything in between, so no wait is circular. A line at exit: rows asked for, rows read.
std::atomic<unsigned long long> g_pff_rows_asked{0}, g_pff_rows_read{0};
std::future<void> pff_row_batch_dedup(const RowBatch &b, std::atomic<uint8_t> *done) {
    static const bool line = [] {
        atexit([] { fprintf(stderr, "stbl: STBL_PF_PARTS e: Engram rows %llu, read %llu (the rest copied)\n", g_pff_rows_asked.load(), g_pff_rows_read.load()); });
        return true;
    }();
    (void)line;
    return std::async(std::launch::async, [b, done] {
        std::atomic<int> next{0};
        std::atomic<bool> ok{true};
        const int items = (int)b.tab.size() * b.n;
        constexpr int kLocks = 64;
        std::vector<std::unordered_map<int64_t, int>> own((size_t)kLocks * b.tab.size());  // (lock, group): row -> its first t * rows + r
        std::vector<std::mutex> mu(kLocks);
        std::unique_ptr<std::atomic<uint8_t>[]> ready(new std::atomic<uint8_t>[(size_t)items * b.rows]());  // 1 in, 2 its read failed
        std::atomic<unsigned long long> asked{0}, nread{0};
        auto work = [&] {
            uint8_t *bounce = b.direct ? (uint8_t *)aligned_alloc(4096, 8192) : nullptr;  // as row_batch_read
            for (int t; ok && (t = next++) < items;) {
                const int g = t / b.n, j = t % b.n;
                const RowTable &tb = *b.tab[g];
                const size_t stride = (size_t)tb.bytes[0] + tb.bytes[1];
                if (b.skip && b.skip[j]) {
                    memset(b.stage + ((size_t)g * b.ncap + j) * b.rows * stride, 0, (size_t)b.rows * stride);
                    done[t].store(1);
                    continue;
                }
                const std::vector<int64_t> rows = b.rows_of(b.ctx, g, b.first + j);
                bool good = true;
                for (int r = 0; r < b.rows && good; r++) {
                    uint8_t *dst = b.stage + (((size_t)g * b.ncap + j) * b.rows + r) * stride;
                    const int k = (int)((uint64_t)rows[r] % kLocks);
                    int src;
                    {
                        std::lock_guard<std::mutex> lk(mu[k]);
                        src = own[(size_t)k * b.tab.size() + g].emplace(rows[r], t * b.rows + r).first->second;
                    }
                    asked++;
                    if (src != t * b.rows + r) {  // another item's (or this item's earlier) copy of the row
                        const int ts = src / b.rows, rs = src % b.rows;
                        int v;
                        while ((v = ready[src].load()) == 0) std::this_thread::yield();
                        if (v == 2) {
                            good = false;
                            break;
                        }
                        memcpy(dst, b.stage + (((size_t)g * b.ncap + ts % b.n) * b.rows + rs) * stride, stride);
                        continue;
                    }
                    nread++;
                    if (!row_part_read(tb, 0, (uint64_t)rows[r], dst, bounce, b.align) ||
                        (tb.bytes[1] && !row_part_read(tb, 1, (uint64_t)rows[r], dst + tb.bytes[0], bounce, b.align)))
                        good = false;
                    ready[src].store(good ? 1 : 2);
                }
                if (!good) ok = false;
                done[t].store(good ? 1 : 2);
            }
            free(bounce);
        };
        run_pool(b.threads, work);
        g_pff_rows_asked += asked.load(), g_pff_rows_read += nread.load();
        if (!ok) throw std::runtime_error("row read failed");
    });
}

// The layer-wise prefill's sub-chunk when STBL_PF_SUB is not set (the load, core/engine_load.cu): kPfSub7 when STBL_PF_FAST asks for
// mode 7 or more (its own GEMMs see the whole sub-chunk; their bits do not depend on it), else dflt.
int pff_load_sub(int dflt) {
    const char *e = getenv("STBL_PF_FAST");
    return e && e[0] && atoi(e) >= 7 && atoi(e) <= kPfModeMax ? kPfSub7 : dflt;
}

// A mode other than 0 .. kPfModeMax is refused (STBL_PF_FAST, stbl_prefill_fast, a split prefill's peer).
void pff_valid(int mode) {
    if (mode < 0 || mode > kPfModeMax)
        throw std::runtime_error("STBL_PF_FAST=" + std::to_string(mode) + ": not a mode (0 exact, 1 the FP8 linears, 2 every dense linear, 3 as 2 "
                                 "with the BF16 matrices as BF16 GEMMs, 4 as 3 with the attention and the experts on the tensor cores, "
                                 "5 as 4 with the mHC mixes as an FP32 GEMM, 6 as 5 with the indexer on FP4 and BF16 MMAs, 7 as 6 with the FP8 linears "
                                 "on block-scaled FP8 MMAs over the whole pass, 8 as 7 with the mHC mixes in the stream's pass, 9 as 8 with the "
                                 "attention as an online softmax, 10 as 9 with the layer's router as a GEMM, 11 as 10 with each position's top 2 "
                                 "routed experts (the two ends' 32 positions all of theirs) and the later ones the pass reads anyway, 12 as 11 with "
                                 "the index picks cut to the top 256)");
}

#ifdef STBL_HAVE_CUBLAS
struct PfFast {
    int mode = -1;
    cublasHandle_t h = nullptr;
    uint8_t *arena = nullptr;
    size_t cap = 0, used = 0;
    uint16_t *x16 = nullptr;
    size_t x16_cap = 0;
    std::unordered_map<const void *, void *> w;
    uint64_t fast = 0, exact = 0;
    unsigned long long *nz = nullptr;  // STBL_PF_FAST_XCHECK's count
    uint8_t *scr = nullptr;  // pff_scratch
    size_t scr_cap = 0;
    void *keep[5] = {};  // pff_keep: 0, 1 pff_fp8n's input codes and scales; 2 .. 4 DeepSeek-V4.1's BF16 rows (ds_kv16)
    size_t keep_cap[5] = {};
    const float *enc_x = nullptr;  // j: the input whose codes keep 0 and 1 hold since pff_enc_mark (n positions, rows enc_ldx apart)
    int enc_n = 0, enc_ldx = 0;
    const float *again = nullptr;  // j: the next pff_fp8n's input, unchanged since it was encoded (pff_again)
    int *drop = nullptr;  // pff_zero_pairs: the output rows of the pairs part 1 leaves out
    size_t drop_cap = 0;
    const float *x16_keep = nullptr;  // J: the input whose BF16 copy in x16 the next pff_x16 calls may take (pff_x16_keep)
    const float *x16_x = nullptr;     // J: the input x16 holds since pff_x16_keep (n positions of k, rows x16_ldx apart)
    int x16_n = 0, x16_k = 0, x16_ldx = 0;
    uint64_t start = 0;  // what MemAvailable fell by while pff_set started cuBLAS and allocated the arena; at least the arena
};
PfFast g_pff;
const float *const kEncMark = reinterpret_cast<const float *>(&g_pff);  // (j: pff_enc_mark's, never an input)

// When no model is open (stbl_ledger_on_idle): the cuBLAS handle, the arena and the converted input freed, the mode kept (the next
// pass's pff_layer makes them again). They belong to the process, not to a model: allocated around the ledger.
void pff_idle() {
    if (g_pff.h) cublasDestroy(g_pff.h);
    if (g_pff.arena) (cudaFree)(g_pff.arena);
    if (g_pff.x16) (cudaFree)(g_pff.x16);
    if (g_pff.nz) (cudaFree)(g_pff.nz);
    if (g_pff.scr) (cudaFree)(g_pff.scr);
    for (void *k : g_pff.keep)
        if (k) (cudaFree)(k);
    if (g_pff.drop) (cudaFree)(g_pff.drop);
    const int mode = g_pff.mode;
    g_pff = PfFast();
    g_pff.mode = mode;
}

__global__ void k_pff_fp8_bf16(__nv_bfloat16 *d, const uint8_t *w, const uint8_t *s, int rows, int k) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const int r = (int)(i / k), c = (int)(i % k);
    const uint8_t x = w[i];
    const int ex = (x >> 3) & 15, man = x & 7;
    float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
    v = ldexpf(x & 0x80 ? -v : v, (int)s[(size_t)(r / 32) * (k / 32) + c / 32] - 127);
    d[i] = __float2bfloat16_rn(v);  // exact: every e4m3 * 2^s is a BF16 value
}
__global__ void k_pff_f32_bf16(__nv_bfloat16 *d, const float *x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2bfloat16_rn(x[i]);
}
__global__ void k_pff_bf16_f32(float *d, const __nv_bfloat16 *w, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __bfloat162float(w[i]);
}
__global__ void k_pff_round(float *y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
}
// x [n / k][k] (rows ldx floats apart) into d packed, as BF16 (round to nearest even; d nullptr: not written). nz (not nullptr): += how
// many of the x are not BF16 values (rounding to BF16 and back changes their bits).
__global__ void k_pff_x16(__nv_bfloat16 *d, const float *x, int ldx, int k, size_t n, unsigned long long *nz) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool odd = false;
    if (i < n) {
        const float v = x[i / k * ldx + i % k];
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        if (d) d[i] = b;
        odd = __float_as_uint(__bfloat162float(b)) != __float_as_uint(v);
    }
    if (nz) {
        const unsigned b = __ballot_sync(0xffffffffu, odd);
        if (b && (threadIdx.x & 31) == 0) atomicAdd(nz, (unsigned long long)__popc(b));
    }
}

uint64_t pfa_mem_available();  // core/pf_auto.cu

// mode: 0 the exact kernels, 1 / 2 as above; sets up cuBLAS and the arena the first time a fast mode is asked for. A fast mode
// that cannot start stops with the reason (the mode stays as it was): it does not fall back to the exact kernels.
void pff_set(int mode) {
    pff_valid(mode);
    if (mode && !g_pff.arena) {  // (a handle without the arena: STBL_PF_ROUTE_DIAG's in an exact pass)
        const char *g = getenv("STBL_PF_FAST_GIB");
        const size_t cap = (size_t)((g && g[0] ? atof(g) : 2.0) * (1 << 30));
        cublasHandle_t h = g_pff.h;
        const uint64_t before = pfa_mem_available();
        if (!h && cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS did not start");
        if ((cudaMalloc)(&g_pff.arena, cap) != cudaSuccess) {  // (the process's, not a model's: not the ledger's; pff_idle frees it)
            cudaGetLastError();
            char why[160];
            snprintf(why, sizeof why, "STBL_PF_FAST: no device memory for its %.1f GiB arena (STBL_PF_FAST_GIB)", cap / (double)(1 << 30));
            throw std::runtime_error(why);
        }
        const uint64_t after = pfa_mem_available();
        g_pff.h = h, g_pff.cap = cap, g_pff.start = std::max<uint64_t>(cap, before > after ? before - after : 0);
        stbl_ledger_on_idle(pff_idle);
        fprintf(stderr, "stbl: STBL_PF_FAST=%d: the prefill's dense linears through tensor-core GEMMs (not bit for bit the decode "
                "path; arena %.1f GiB, %.2f GiB with cuBLAS's own)\n", mode, g_pff.cap / (double)(1 << 30), g_pff.start / (double)(1 << 30));
        fprintf(stderr, "stbl: STBL_PF_FAST: prompts of fewer than STBL_PF_MIN positions and every decoded token run the decode path's exact "
                "arithmetic in every mode\n");
    }
    g_pff.mode = mode;
}

// What a fast mode asked for at the load (STBL_PF_FAST=1|2|3) holds besides the expert cache: the arena (STBL_PF_FAST_GIB) and
// 1.75 GiB more for cuBLAS and the input buffer (on a 128 GB DGX Spark with DeepSeek-V4.1-Flash, without it the fast prefill
// took 2.3 GiB of free memory and 0.9 to 1.3 GiB of the engine was swapped out). The load keeps it out of the cache; 0 otherwise.
double pff_load_reserve_gib() {
    const char *e = getenv("STBL_PF_FAST");
    const int mode = e && e[0] ? atoi(e) : 0;
    if (mode < 1 || mode > kPfModeMax) return 0;
    const char *g = getenv("STBL_PF_FAST_GIB");
    return (g && g[0] ? atof(g) : 2.0) + 1.75;
}

// The mode in use; before pff_set, the one STBL_PF_FAST asks for. Starts nothing: the load asks for the parts while it counts the
// prefill's buffers, before it sizes the expert cache, and pff_load_reserve_gib's room is for what pff_set takes.
int pff_want() {
    if (g_pff.mode >= 0) return g_pff.mode;
    const char *e = getenv("STBL_PF_FAST");
    const int mode = e && e[0] ? atoi(e) : 0;
    pff_valid(mode);
    return mode;
}
int pff_mode() {
    if (g_pff.mode < 0) pff_set(pff_want());
    return g_pff.mode;
}
// cuBLAS and the arena, when the mode is a fast one and they are not there (the load, once the expert cache is allocated).
void pff_start() {
    if (pff_mode() > 0 && !g_pff.h) pff_set(g_pff.mode);
}

// Of the kept_gib the load kept out of the expert cache for a fast mode, the bytes not taken yet: a pass allocates the converted input, the
// scratch, pff_keep's buffers and cuBLAS's own as it runs. Mode 0: none.
uint64_t pff_unspent(double kept_gib) {
    if (g_pff.mode <= 0) return 0;
    uint64_t held = g_pff.start + g_pff.x16_cap * 2 + g_pff.scr_cap;
    for (const size_t b : g_pff.keep_cap) held += b;
    const uint64_t kept = (uint64_t)(kept_gib * (1LL << 30));
    return kept > held ? kept - held : 0;
}

// Whether a pass of n positions is too short for modes 1 .. 6's GEMMs: fewer than 32 positions (the last pass of a long prompt) take
// the exact kernels for the dense linears and the mHC mixes, the other parts keep the mode (said once). From 7 every length takes it.
bool pff_short(int n) {
    if (n >= 32 || g_pff.mode >= 7) return false;
    static bool said = false;
    if (!said)
        fprintf(stderr, "stbl: STBL_PF_FAST=%d: a pass of %d positions (fewer than 32): its dense linears and mHC mixes take the exact kernels, the "
                "other parts keep the mode (said once)\n", g_pff.mode, n);
    said = true;
    return true;
}

// The parts beyond the dense linears: STBL_PF_PARTS's (mode 3 or more), else the mode's; less STBL_PF_PLAIN's.
uint64_t pff_parts() {
    const int mode = pff_want();
    static const int64_t env = pff_parts_env();
    static const uint64_t plain = pff_plain_env();
    if (env >= 0) {
        if (mode < 3) throw std::runtime_error("STBL_PF_PARTS needs STBL_PF_FAST 3 or more (the dense linears it builds on, the room kept at the load)");
        return ((uint64_t)env | kPfEng) & ~plain;
    }
    constexpr uint64_t l4 = kPfpAhead | kPfpAttn | kPfpKv16 | kPfpAttn32 | kPfpExperts, l6 = l4 | kPfpMhc | kPfpIndex | kPfpIdx4, l7 = l6 | kPfpFp8n;
    constexpr uint64_t l10 = l7 | kPfpFold | kPfpAttnOn | kPfpRouter;
    static const uint64_t level[kPfModeMax + 1] = {0, kPfpAhead, kPfpAhead, kPfpAhead, l4, l4 | kPfpMhc, l6, l7, l7 | kPfpFold,
                                                   l7 | kPfpFold | kPfpAttnOn, l10, l10 | kPfpOea, l10 | kPfpOea | kPfpTop};
    return (level[mode] | kPfEng) & ~plain;
}
bool pff_part(uint64_t bit) { return (pff_parts() & bit) != 0; }
bool pff_fp8n(stbl_model *m, float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, bool round_out, int group_rows);

// A layer begins: its predecessor's converted weights go (once the kernels that read them have run). A fast mode whose handle and
// arena pff_idle freed (every model closed since) gets them again here, at a pass's first layer.
void pff_layer(stbl_model *m) {
    if (g_pff.mode > 0 && !g_pff.h) pff_set(g_pff.mode);
    if (!pff_mode() || !g_pff.used) return;
    CK(cudaStreamSynchronize(m->st));
    g_pff.used = 0, g_pff.w.clear();
}

void *pff_take(size_t bytes) {
    bytes = (bytes + 255) & ~(size_t)255;
    if (g_pff.used + bytes > g_pff.cap) {
        static bool said = false;
        if (!said)
            fprintf(stderr, "stbl: STBL_PF_FAST=%d: a layer's converted weights do not fit in the %.2f GiB arena: the matrices left out take the "
                    "exact kernels, which are slower; STBL_PF_FAST_GIB makes it larger (said once)\n", g_pff.mode, g_pff.cap / (double)(1 << 30));
        said = true;
        return nullptr;
    }
    void *p = g_pff.arena + g_pff.used;
    g_pff.used += bytes;
    return p;
}

// x [n][k] (rows ldx floats apart) into g_pff.x16 packed, as BF16, when conv. STBL_PF_FAST_XCHECK set: a line gives how many of the
// n * k inputs of this rows x k product are not BF16 values, and the arena's bytes in use.
void pff_x16(stbl_model *m, const float *x, int ldx, int k, int n, int rows, bool conv) {
    static const bool xcheck = [] { const char *e = getenv("STBL_PF_FAST_XCHECK"); return e && e[0] && strcmp(e, "0"); }();
    if (!conv && !xcheck) return;
    if (conv && !xcheck && g_pff.x16_keep && x == g_pff.x16_keep && x == g_pff.x16_x && n == g_pff.x16_n && k == g_pff.x16_k && ldx == g_pff.x16_ldx) {
        static bool said = false;  // J: x16 holds these rows already
        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS J: one BF16 conversion of an input for the BF16 linears on it (said once)\n");
        said = true;
        return;
    }
    if (conv) g_pff.x16_x = g_pff.x16_keep == x ? x : nullptr, g_pff.x16_n = n, g_pff.x16_k = k, g_pff.x16_ldx = ldx;
    cudaStream_t st = m->st;
    const size_t xn = (size_t)n * k;
    if (conv && xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    if (xcheck && !g_pff.nz) CK((cudaMalloc)(&g_pff.nz, sizeof *g_pff.nz));
    if (xcheck) CK(cudaMemsetAsync(g_pff.nz, 0, sizeof *g_pff.nz, st));
    k_pff_x16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>(conv ? (__nv_bfloat16 *)g_pff.x16 : nullptr, x, ldx, k, xn, xcheck ? g_pff.nz : nullptr);
    if (!xcheck) return;
    unsigned long long nz = 0;
    CK(cudaMemcpyAsync(&nz, g_pff.nz, sizeof nz, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    fprintf(stderr, "stbl: STBL_PF_FAST_XCHECK: mode %d, %d x %d, %d positions: %llu of %zu inputs not BF16 values; arena %zu bytes in use\n",
            g_pff.mode, rows, k, n, nz, xn, g_pff.used);
}

// J: until pff_x16_keep(nullptr), the pff_x16 calls on x (the same rows) after the first take its BF16 copy as it is in x16. The caller keeps x
// unchanged and runs nothing else that writes x16 in between (only pff_gemm16 on x). E: the two routers (core/prefill_pass.cu) take it too.
void pff_x16_keep(const float *x) { g_pff.x16_keep = x, g_pff.x16_x = nullptr; }

// STBL_PF_FAST=3: y = w16 x as a BF16 GEMM (cuBLAS: A and B CUDA_R_16BF, C CUDA_R_32F, CUBLAS_COMPUTE_32F) on the BF16 matrix and x
// rounded to BF16, rounded to BF16 when round_out.
void pff_gemm16(stbl_model *m, const void *w16, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    pff_x16(m, x, ldx, k, n, rows, true);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, m->st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w16, CUDA_R_16BF, k, g_pff.x16, CUDA_R_16BF, k, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, m->st>>>(y, (size_t)n * rows);
    g_pff.fast++;
}

// y [n][rows] = w [rows][k] x [n][k] (x: FP8-quantized when the linear is FP8); true when it took it.
bool pff_linear(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out) {
    const int mode = pff_mode();
    if (!mode || pff_short(n)) return false;
    const bool fp8 = l.type == DT_F8_E4M3;
    if (!fp8 && mode < 2) return false;
    if (fp8 && (l.rows % 32 || l.k % 32)) return false;
    const size_t wn = (size_t)l.rows * l.k;
    cudaStream_t st = m->st;
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    cublasStatus_t rc;
    if (fp8 && pff_part(kPfpFp8n) && pff_fp8n(m, y, l.w, l.s, x, l.k, l.rows, l.k, n, round_out, 0)) return true;  // STBL_PF_PARTS n
    if (fp8) {
        void *&w16 = g_pff.w[l.w];
        if (!w16) {
            if (!(w16 = pff_take(wn * 2))) {
                g_pff.w.erase(l.w), g_pff.exact++;
                return false;
            }
            k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)l.w, (const uint8_t *)l.s, l.rows, l.k);
        }
        const size_t xn = (size_t)n * l.k;
        if (xn > g_pff.x16_cap) {
            CK(cudaStreamSynchronize(st));
            if (g_pff.x16) CK((cudaFree)(g_pff.x16));
            g_pff.x16_cap = xn * 2;
            CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));
        }
        k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w16, CUDA_R_16BF, l.k, g_pff.x16, CUDA_R_16BF, l.k, &zero, y,
                          CUDA_R_32F, l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else {
        if (mode >= 3 && l.type == DT_BF16) {
            pff_gemm16(m, l.w, l.rows, l.k, y, x, l.k, n, round_out);
            return true;
        }
        const void *w32 = l.w;
        if (l.type == DT_BF16) {
            void *&c = g_pff.w[l.w];
            if (!c) {
                if (!(c = pff_take(wn * 4))) {
                    g_pff.w.erase(l.w), g_pff.exact++;
                    return false;
                }
                k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((float *)c, (const __nv_bfloat16 *)l.w, wn);
            }
            w32 = c;
        } else if (l.type != DT_F32) {
            return false;
        }
        rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, l.rows, n, l.k, &one, w32, CUDA_R_32F, l.k, x, CUDA_R_32F, l.k, &zero, y, CUDA_R_32F,
                          l.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * l.rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * l.rows);
    g_pff.fast++;
    return true;
}

// A grouped FP8 linear (stbl_pf_strided with group_rows: DeepSeek's wo_a): rows in groups of group_rows, group g reading
// k inputs at x + g * k of each position's ldx; y [n][rows] at ldy. One GEMM a group. True when it took it.
bool pff_grouped_fp8(stbl_model *m, float *y, const void *w, const void *s, const float *x, int ldx, int ldy, int rows, int k, int n,
                     bool round_out, int group_rows) {
    if (!pff_mode() || pff_short(n) || group_rows <= 0 || rows % group_rows || rows % 32 || k % 32 || ldy != rows) return false;
    const int G = rows / group_rows;
    if (ldx != G * k) return false;
    if (pff_part(kPfpFp8n) && pff_fp8n(m, y, w, s, x, ldx, rows, k, n, round_out, group_rows)) return true;  // STBL_PF_PARTS n
    const size_t wn = (size_t)rows * k, xn = (size_t)n * ldx;
    cudaStream_t st = m->st;
    void *&w16 = g_pff.w[w];
    if (!w16) {
        if (!(w16 = pff_take(wn * 2))) {
            g_pff.w.erase(w), g_pff.exact++;
            return false;
        }
        k_pff_fp8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)w, (const uint8_t *)s, rows, k);
    }
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));
    }
    k_pff_f32_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, x, xn);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    for (int g = 0; g < G; g++) {
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, group_rows, n, k, &one, (const __nv_bfloat16 *)w16 + (size_t)g * group_rows * k,
                                               CUDA_R_16BF, k, g_pff.x16 + (size_t)g * k, CUDA_R_16BF, ldx, &zero, y + (size_t)g * group_rows, CUDA_R_32F, ldy,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    }
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * rows);
    g_pff.fast++;
    return true;
}

// ---- The other models' dense linears (their recipes call these from their layer-wise prefill, with the weights in their own
// forms; DeepSeek-V4.1's go through pf_linear above). Each takes y [n][rows] = W [rows][k] x [n][k] (x's rows ldx >= k floats
// apart, y packed) and returns true when it took it; false (nothing queued): the caller runs its exact kernels.

// A wv12 block (core/wv12_format.h: dense, then rows 48-byte records, then the escapes esc) back into its values as F32: one
// thread a (row, lane), in the order of wv12::decode_block (stages in order, the lane's values t = 0..15, an escape its next one).
__global__ void k_pff_wv12_f32(float *d, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int rows, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 32) return;
    const int r = i / 32, lane = i % 32, ns = k / 512;
    const uint8_t *R = rec + (size_t)r * 48;  // wv12::Rec: start (4 bytes, little-endian), base, 11 pad, cnt[32]
    uint32_t cur = (uint32_t)R[0] | (uint32_t)R[1] << 8 | (uint32_t)R[2] << 16 | (uint32_t)R[3] << 24;
    for (int l = 0; l < lane; l++) cur += R[16 + l];
    const uint32_t base = R[4];
    for (int s = 0; s < ns; s++) {
        const uint8_t *st = dense + ((size_t)r * ns + s) * 768;
        float *o = d + (size_t)r * k + s * 512;
        for (int t = 0; t < 16; t++) {
            const uint32_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15u;
            const uint32_t b = nib == 15u ? esc[cur++] : ((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu);
            o[((t / 8) * 32 + lane) * 8 + t % 8] = __uint_as_float(b << 16);
        }
    }
}
// The same into BF16 (STBL_PF_FAST=3): the bits k_pff_wv12_f32 widens.
__global__ void k_pff_wv12_bf16(uint16_t *d, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int rows, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 32) return;
    const int r = i / 32, lane = i % 32, ns = k / 512;
    const uint8_t *R = rec + (size_t)r * 48;
    uint32_t cur = (uint32_t)R[0] | (uint32_t)R[1] << 8 | (uint32_t)R[2] << 16 | (uint32_t)R[3] << 24;
    for (int l = 0; l < lane; l++) cur += R[16 + l];
    const uint32_t base = R[4];
    for (int s = 0; s < ns; s++) {
        const uint8_t *st = dense + ((size_t)r * ns + s) * 768;
        uint16_t *o = d + (size_t)r * k + s * 512;
        for (int t = 0; t < 16; t++) {
            const uint32_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15u;
            const uint32_t b = nib == 15u ? esc[cur++] : ((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu);
            o[((t / 8) * 32 + lane) * 8 + t % 8] = (uint16_t)b;
        }
    }
}
// An MXFP8 matrix (E4M3 [rows][k], one E8M0 scale per 1 x 32: s [rows][k / 32]) into BF16: exact, as k_pff_fp8_bf16.
__global__ void k_pff_mx8_bf16(__nv_bfloat16 *d, const uint8_t *w, const uint8_t *s, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t x = w[i];
    const int ex = (x >> 3) & 15, man = x & 7;
    float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
    v = ldexpf(x & 0x80 ? -v : v, (int)s[i / 32] - 127);
    d[i] = __float2bfloat16_rn(v);
}

// y = w32 x as STBL_PF_FAST=2's FP32 GEMM, rounded to BF16 when round_out.
void pff_gemm32(stbl_model *m, const float *w32, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, m->st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w32, CUDA_R_32F, k, x, CUDA_R_32F, ldx, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, m->st>>>(y, (size_t)n * rows);
    g_pff.fast++;
}

// STBL_PF_FAST=2, a matrix of BF16 values: given as BF16 (w16), as a wv12 block (dense, rec, esc), or through dec(stage), which
// queues its BF16 values into a stage (false: a shape it does not take). Its exact F32 copy goes into the arena once a layer (keyed
// by key, the recipe's pointer to the matrix; a stage sits past the copy and is given back once the widening is queued: a later
// stage is written after it ran), then pff_gemm32: the numbers the exact kernels multiply, added in another order.
// STBL_PF_FAST=3: w16 as it is, a wv12 / F11 matrix's BF16 values into the arena once a layer (the stage is the copy), then pff_gemm16.
template <class Dec>
bool pff_w16(stbl_model *m, const void *key, const void *w16, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, float *y,
             const float *x, int ldx, int n, bool round_out, Dec &&dec) {
    const int mode = pff_mode();
    if (mode < 2 || pff_short(n) || ldx < k || (dense && (rows % 4 || k % 512))) return false;
    const size_t wn = (size_t)rows * k;
    cudaStream_t st = m->st;
    if (mode >= 3) {
        const void *w = w16;
        if (!w) {
            void *&c = g_pff.w[key];
            if (!c) {
                const size_t at = g_pff.used;
                if (!(c = pff_take(wn * 2)) || (!dense && !dec((uint16_t *)c))) {
                    g_pff.used = at, g_pff.w.erase(key), g_pff.exact++;
                    return false;
                }
                if (dense) k_pff_wv12_bf16<<<(unsigned)((rows * 32 + 255) / 256), 256, 0, st>>>((uint16_t *)c, (const uint8_t *)dense, (const uint8_t *)rec, esc, rows, k);
            }
            w = c;
        }
        pff_gemm16(m, w, rows, k, y, x, ldx, n, round_out);
        return true;
    }
    void *&c = g_pff.w[key];
    if (!c) {
        const size_t at = g_pff.used;
        uint16_t *stage = nullptr;
        if (!(c = pff_take(wn * 4)) || (!w16 && !dense && (!(stage = (uint16_t *)pff_take(wn * 2)) || !dec(stage)))) {
            g_pff.used = at, g_pff.w.erase(key), g_pff.exact++;
            return false;
        }
        if (dense) k_pff_wv12_f32<<<(unsigned)((rows * 32 + 255) / 256), 256, 0, st>>>((float *)c, (const uint8_t *)dense, (const uint8_t *)rec, esc, rows, k);
        else k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((float *)c, (const __nv_bfloat16 *)(w16 ? w16 : stage), wn);
        g_pff.used = at + ((wn * 4 + 255) & ~(size_t)255);
    }
    pff_x16(m, x, ldx, k, n, rows, false);  // (STBL_PF_FAST_XCHECK's line only)
    pff_gemm32(m, (const float *)c, rows, k, y, x, ldx, n, round_out);
    return true;
}
bool pff_bf16(stbl_model *m, const void *w16, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    return pff_w16(m, w16, w16, nullptr, nullptr, nullptr, rows, k, y, x, ldx, n, round_out, [](uint16_t *) { return false; });
}
bool pff_wv12(stbl_model *m, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, float *y, const float *x, int ldx, int n,
              bool round_out) {
    return pff_w16(m, dense, nullptr, dense, rec, esc, rows, k, y, x, ldx, n, round_out, [](uint16_t *) { return false; });
}

// An F11 block (core/f11_format.h; stbl_f11_decode: its BF16 values, bit for bit).
bool pff_f11(stbl_model *m, const void *blk, int rows, int k, float *y, const float *x, int ldx, int n, bool round_out) {
    return pff_w16(m, blk, nullptr, nullptr, nullptr, nullptr, rows, k, y, x, ldx, n, round_out,
                   [&](uint16_t *d) { return stbl_f11_decode(d, blk, rows, k, nullptr, m->st) != 0; });
}

// STBL_PF_FAST=1 or 2, an MXFP8 matrix (w, s as k_pff_mx8_bf16) on inputs the caller quantized to MXFP8 by the model's own rule
// (xq [n][k] E4M3, xsc [n][k / 32] E8M0, queued on the stream): both copied into BF16 exactly (the weights once a layer, in the
// arena) and a BF16 GEMM with FP32 accumulation, rounded to BF16 when round_out -- as STBL_PF_FAST=1 takes the 32 x 32-block FP8
// linears.
bool pff_mx8(stbl_model *m, const void *w, const void *s, int rows, int k, float *y, const uint8_t *xq, const uint8_t *xsc, int n, bool round_out) {
    if (pff_mode() < 1 || pff_short(n) || k % 32) return false;
    const size_t wn = (size_t)rows * k, xn = (size_t)n * k;
    cudaStream_t st = m->st;
    void *&w16 = g_pff.w[w];
    if (!w16) {
        if (!(w16 = pff_take(wn * 2))) {
            g_pff.w.erase(w), g_pff.exact++;
            return false;
        }
        k_pff_mx8_bf16<<<(unsigned)((wn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)w16, (const uint8_t *)w, (const uint8_t *)s, wn);
    }
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    k_pff_mx8_bf16<<<(unsigned)((xn + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)g_pff.x16, xq, xsc, xn);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w16, CUDA_R_16BF, k, g_pff.x16, CUDA_R_16BF, k, &zero, y,
                                           CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    if (round_out) k_pff_round<<<(unsigned)(((size_t)n * rows + 255) / 256), 256, 0, st>>>(y, (size_t)n * rows);
    g_pff.fast++;
    return true;
}

void *pff_scratch(stbl_model *m, size_t bytes);

// STBL_PF_FAST=4, grouped BF16 GEMMs (a recipe's routed experts): rows q0[g] .. q0[g] + cnt[g] - 1 of y [q][rows] = the BF16 matrix
// [rows][k] at slot[g] + at times those rows of the inputs (row r of x at xi[r], xi null: at r; rows ldx floats apart), for g < ne;
// the items' rows together are 0 .. q - 1. The inputs rounded to BF16 into g_pff.x16 (stbl_pf_gather16), one GEMM an item (BF16
// operands, FP32 accumulation and output), y rounded to BF16 when round_out. esc not null: the matrices are f12 blocks (their escapes in
// esc), decoded into pff_scratch kPffF12 at a time, each batch's GEMMs before the next one's decode on the stream. False (nothing
// queued): no cuBLAS handle, q < 1, or no scratch.
constexpr int kPffF12 = 16;  // (Hy4-flash's gate_up: 151 MB)
bool pff_tc_items(stbl_model *m, int ne, const uint8_t *const *slot, uint64_t at, const int *q0, const int *cnt, const float *x, const int *xi,
                  int ldx, int rows, int k, float *y, int q, bool round_out, const uint16_t *esc = nullptr) {
    if (!g_pff.h || q < 1) return false;
    cudaStream_t st = m->st;
    const size_t wn = (size_t)rows * k;
    uint16_t *const dec = esc ? (uint16_t *)pff_scratch(m, std::min(ne, kPffF12) * wn * 2) : nullptr;
    if (esc && !dec) return false;
    const size_t xn = (size_t)q * k;
    if (xn > g_pff.x16_cap) {
        CK(cudaStreamSynchronize(st));
        if (g_pff.x16) CK((cudaFree)(g_pff.x16));
        g_pff.x16_cap = xn * 2;
        CK((cudaMalloc)(&g_pff.x16, g_pff.x16_cap * 2));  // (the process's, as pff_linear's: not the ledger's; pff_idle frees it)
    }
    stbl_pf_gather16(g_pff.x16, x, xi, ldx, k, q, st);
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, st);
    for (int g = 0; g < ne; g++) {
        const void *w = slot[g] + at;
        if (esc) {
            if (g % kPffF12 == 0) {
                const uint8_t *b[kPffF12];
                const int nb = std::min(kPffF12, ne - g);
                for (int i = 0; i < nb; i++) b[i] = slot[g + i] + at;
                if (!stbl_pf_f12_bf16(dec, b, nb, esc, rows, k, st)) throw std::runtime_error("STBL_PF_FAST: an f12 block the decoder does not take");
            }
            w = dec + (g % kPffF12) * wn;
        }
        if (cnt[g] < 1) continue;
        const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cnt[g], k, &one, w, CUDA_R_16BF, k,
                                               g_pff.x16 + (size_t)q0[g] * k, CUDA_R_16BF, k, &zero, y + (size_t)q0[g] * rows, CUDA_R_32F, rows,
                                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    }
    if (round_out) k_pff_round<<<(unsigned)(((size_t)q * rows + 255) / 256), 256, 0, st>>>(y, (size_t)q * rows);
    g_pff.fast++;
    return true;
}

// STBL_PF_FAST=4: device scratch of at least bytes (its contents not kept from call to call; the process's, as x16: pff_idle frees
// it), grown as needed once the stream's work before is done. nullptr: no cuBLAS handle or no device memory for it.
void *pff_scratch(stbl_model *m, size_t bytes) {
    if (!g_pff.h) return nullptr;
    if (bytes > g_pff.scr_cap) {
        CK(cudaStreamSynchronize(m->st));
        if (g_pff.scr) CK((cudaFree)(g_pff.scr));
        g_pff.scr = nullptr, g_pff.scr_cap = 0;
        if ((cudaMalloc)(&g_pff.scr, bytes) != cudaSuccess) {
            cudaGetLastError();
            g_pff.scr = nullptr;
            return nullptr;
        }
        g_pff.scr_cap = bytes;
    }
    return g_pff.scr;
}

// STBL_PF_FAST_CHECK=N: the first N linears also run the fast path into scratch after the exact one, and a line gives the
// largest difference between the two outputs against the largest output (the exact outputs are the ones used).
void pff_check(stbl_model *m, const Linear &l, const float *y, const float *x, int n, bool round_out) {
    static int left = [] { const char *e = getenv("STBL_PF_FAST_CHECK"); return e && e[0] ? atoi(e) : 0; }();
    if (left <= 0 || n < 32) return;
    const int keep = g_pff.mode;
    if (g_pff.mode < 0) pff_mode();
    if (!g_pff.h) {
        g_pff.cap = (size_t)2 << 30;
        if (cublasCreate(&g_pff.h) != CUBLAS_STATUS_SUCCESS || (cudaMalloc)(&g_pff.arena, g_pff.cap) != cudaSuccess) return;
        stbl_ledger_on_idle(pff_idle);
    }
    g_pff.mode = 2;
    float *t;
    CK(cudaMalloc(&t, (size_t)n * l.rows * 4));
    const bool ok = pff_linear(m, l, t, x, n, round_out);
    g_pff.mode = keep < 0 ? 0 : keep;
    if (ok) {
        std::vector<float> a((size_t)n * l.rows), b(a.size());
        CK(cudaMemcpyAsync(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(b.data(), t, b.size() * 4, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        double md = 0, mx = 0, sd = 0, sa = 0;
        size_t nd = 0;
        for (size_t i = 0; i < a.size(); i++) {
            const double d = fabs((double)a[i] - b[i]);
            md = std::max(md, d), mx = std::max(mx, fabs((double)a[i])), sd += d, sa += fabs((double)a[i]), nd += d != 0;
        }
        fprintf(stderr, "stbl: STBL_PF_FAST_CHECK: %s %d x %d, %d positions%s: largest output %.4g, largest difference %.3g, mean difference / mean "
                "output %.3g, %.1f%% of outputs differ\n", l.type == DT_F8_E4M3 ? "FP8" : l.type == DT_BF16 ? "BF16" : "F32", l.rows, l.k, n,
                round_out ? " (rounded to BF16)" : "", mx, md, sa > 0 ? sd / sa : 0.0, 100.0 * nd / a.size());
        left--;
    } else {
        CK(cudaStreamSynchronize(m->st));
    }
    CK(cudaFree(t));
}

// y [n] rows ldy floats apart = w32 [rows][k] x [n][k] (rows ldx floats apart), all F32, in IEEE FP32 throughout
// (CUBLAS_COMPUTE_32F_PEDANTIC: no TF32, no reduced-precision steps): the products of the exact kernels, added in another order.
void pff_sgemm_strict(stbl_model *m, const float *w32, int rows, int k, float *y, int ldy, const float *x, int ldx, int n) {
    const float one = 1.f, zero = 0.f;
    cublasSetStream(g_pff.h, m->st);
    const cublasStatus_t rc = cublasGemmEx(g_pff.h, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, w32, CUDA_R_32F, k, x, CUDA_R_32F, ldx, &zero, y,
                                           CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_FAST: cuBLAS GEMM failed (status " + std::to_string((int)rc) + ")");
    g_pff.fast++;
}

// kPfpMhc (STBL_PF_FAST=5, STBL_PF_PARTS m): stbl_pf_hc_mixes with its hc_fn product (fn [mix][hc * dim] F32, as loaded) as a strict
// FP32 GEMM into part's first mix columns (rows 65 floats apart); the sum of squares and the mixes as before (stbl_pf_hc_mixes_part).
// False (nothing queued): fewer than 32 positions, no handle.
bool pff_hc_mixes(stbl_model *m, float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale, const float *base,
                  int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part) {
    const int n = hc * dim, mix = (2 + hc) * hc;
    if (pff_short(n_pos) || !g_pff.h || mix > 64) return false;
    pff_sgemm_strict(m, fn, mix, n, part, 65, x, n, n_pos);
    stbl_pf_hc_mixes_part(pre, post, comb, x, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, part, m->st);
    return true;
}

// G (pf_fold2.cu): the fold of side / in16 / variant v (stbl_pf_fold2) into partial, then fin and the mixes in one kernel (part written as
// stbl_pf_hcf's fin writes it); every output bit of the fold and the mixes it stands for. False (nothing queued): G off, or a shape or an
// alignment the kernel does not take -- the caller runs its fold as before.
bool pff_fold2(stbl_model *m, float *pre, float *post, float *comb, float *part, float *partial, int side, int in16, int v, const void *x, const void *res,
               void *copy, void *hb, const float *hp, const float *hcomb, const float *fn, const float *scale, const float *base, int hc, int dim, int iters,
               float norm_eps, float hc_eps, int n_pos) {
    if (!pff_part(kPfpFold2) || !stbl_pf_fold2(side, in16, v, partial, x, res, copy, hb, hp, hcomb, fn, hc, dim, n_pos, m->st)) return false;
    stbl_pf_fold2_mix(pre, post, comb, part, partial, hc * dim / 1024, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);  // (hc 4: the fold took it)
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS G: the folds through pf_fold2.cu (said once)\n");
    said = true;
    g_pff.fast++;
    return true;
}

// Y: pff_fold2's attention side on the stream stbl_pf_sum_back would have left in res, made on the way into copy (stbl_pf_fold2_post).
// False (nothing queued): no scratch, or a shape the kernel does not take.
bool pff_fold2_post(stbl_model *m, float *pre, float *post, float *comb, float *part, const void *eo, const float *shared, const void *res, void *copy,
                    const float *hp, const float *hcomb, const float *fn, const float *scale, const float *base, int K, int hc, int dim, int iters,
                    float norm_eps, float hc_eps, int n_pos) {
    float *partial = (float *)pff_scratch(m, stbl_pf_hcf_bytes(hc, dim, n_pos));
    if (!partial || !stbl_pf_fold2_post(partial, eo, shared, res, copy, hp, hcomb, fn, K, hc, dim, n_pos, m->st)) return false;
    stbl_pf_fold2_mix(pre, post, comb, part, partial, hc * dim / 1024, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);  // (hc 4)
    g_pff.fast++;
    return true;
}

// kPfpFold (STBL_PF_FAST=8, STBL_PF_PARTS f): stbl_pf_hc_mixes with its hc_fn product and sum of squares in one pass over the stream
// (ops/pf_hcfold.cu stbl_pf_hcf, into part's first 25 columns) -- x [n_pos][hc * dim] (res null), or, res not null, the stream
// hc_post(x [n_pos][dim], res, hp, hcomb) written into out on the way (k_hc_post's bits) -- then the mixes as before
// (stbl_pf_hc_mixes_only). False (nothing queued, out not written): fewer than 32 positions in modes 3 .. 6, no handle or scratch, a
// shape it does not take.
bool pff_hc_fold(stbl_model *m, float *pre, float *post, float *comb, float *out, const float *x, const float *res, const float *hp, const float *hcomb,
                 const float *fn, const float *scale, const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part) {
    if (pff_short(n_pos) || !g_pff.h) return false;
    float *partial = (float *)pff_scratch(m, stbl_pf_hcf_bytes(hc, dim, n_pos));
    if (!partial) return false;
    if (!res && !out && pff_fold2(m, pre, post, comb, part, partial, 0, 0, 1, x, nullptr, nullptr, nullptr, nullptr, nullptr, fn, scale, base, hc, dim, iters,
                                  norm_eps, hc_eps, n_pos))  // G: the attention side's fold of an FP32 stream
        return true;
    if (!stbl_pf_hcf(part, partial, out, x, res, hp, hcomb, fn, hc, dim, n_pos, m->st)) return false;
    stbl_pf_hc_mixes_only(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);
    g_pff.fast++;
    return true;
}

// Process-owned device buffer i (< 5) of at least bytes, as pff_scratch (pff_idle frees it), but its contents kept from call to call
// while it does not grow (growing: once the stream's work before is done, the contents lost). nullptr: no handle or no device memory.
void *pff_keep(stbl_model *m, int i, size_t bytes) {
    if (!g_pff.h) return nullptr;
    if (bytes > g_pff.keep_cap[i]) {
        CK(cudaStreamSynchronize(m->st));
        if (i < 2) g_pff.enc_x = nullptr;  // (j: the codes go)
        if (g_pff.keep[i]) CK((cudaFree)(g_pff.keep[i]));
        g_pff.keep[i] = nullptr, g_pff.keep_cap[i] = 0;
        if ((cudaMalloc)(&g_pff.keep[i], bytes) != cudaSuccess) {
            cudaGetLastError();
            g_pff.keep[i] = nullptr;
            return nullptr;
        }
        g_pff.keep_cap[i] = bytes;
    }
    return g_pff.keep[i];
}

// kPfpFp8n (STBL_PF_PARTS n): an FP8 linear (pff_linear's, or pff_grouped_fp8's with group_rows) on block-scaled FP8 MMAs
// (models/deepseek_v41/kernels_pftcx.cu stbl_pf_fp8n: the weights' codes and scales as they are, the inputs' codes recovered
// exactly), in pff_keep's buffers 0 and 1. False (nothing queued): fewer than 32 positions, a shape or a build it does not take.
// j (pff_again): an input encoded since pff_enc_mark, unchanged since, takes the codes in keep 0 and 1 (mx8_gemm alone, the same bits).
// W (STBL_PF_PARTS W): the GEMM through kernels_pfmx8w.cu where it takes the shape (stbl_pf_mx8w / stbl_pf_mx8w_codes: every bit the same);
// T (with W) first through kernels_pfmx8d.cu (stbl_pf_mx8d / stbl_pf_mx8d_codes: every bit of W's), W's where it does not take the shape.
int pff_fp8n_codes(stbl_model *m, float *y, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n, bool round_out,
                   int group_rows) {
    if (pff_part(kPfpMx8w) && ((pff_part(kPfpMx8d) && stbl_pf_mx8d_codes(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, 0, m->st)) ||
                               stbl_pf_mx8w_codes(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, m->st)))
        return 1;
    return stbl_pf_fp8n_codes(y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows, m->st);
}
bool pff_fp8n(stbl_model *m, float *y, const void *w, const void *s, const float *x, int ldx, int rows, int k, int n, bool round_out, int group_rows) {
    const bool mark = g_pff.enc_x == kEncMark;
    const bool again = g_pff.again && g_pff.again == x && g_pff.enc_x == x && g_pff.enc_n == n && g_pff.enc_ldx == ldx;
    g_pff.again = nullptr;
    if (pff_short(n) || !g_pff.h || ldx % 32) {
        g_pff.enc_x = nullptr;
        return false;
    }
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * ldx), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (ldx / 32));
    if (!xc || !xs) {
        g_pff.enc_x = nullptr;
        return false;
    }
    if (again && g_pff.enc_x == x) {  // (pff_keep did not grow)
        if (!pff_fp8n_codes(m, y, w, s, xc, xs, ldx, rows, k, n, round_out, group_rows)) return false;
        static bool said = false;
        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS j: one input encoding for two FP8 linears (said once)\n");
        said = true;
    } else {
        g_pff.enc_x = nullptr;
        if (!(pff_part(kPfpMx8w) && ((pff_part(kPfpMx8d) && stbl_pf_mx8d(y, w, s, x, ldx, rows, k, n, round_out, group_rows, xc, xs, m->st)) ||
                                     stbl_pf_mx8w(y, w, s, x, ldx, rows, k, n, round_out, group_rows, xc, xs, m->st))) &&
            !stbl_pf_fp8n(y, w, s, x, ldx, rows, k, n, round_out, group_rows, xc, xs, m->st))
            return false;
        if (mark) g_pff.enc_x = x, g_pff.enc_n = n, g_pff.enc_ldx = ldx;
    }
    g_pff.fast++;
    return true;
}
// j: the next pff_fp8n's encoding may be reused (by a pff_again before the one after it); pff_again(x): the next pff_fp8n's input is x as
// that encoding read it.
void pff_enc_mark() { g_pff.enc_x = kEncMark; }
void pff_again(const float *x) { g_pff.again = x; }

// h: the attention output o [n][heads * width] (rows heads * width floats apart; cs: the rows' (cos, sin) pairs) into wo_a's input codes
// (keep 0 and 1, stbl_pf_rq_codes) when wo_a (w: rows, k, group_rows) would take the codes (stbl_pf_fp8n_ok) -- then pff_h_gemm runs it;
// o is not written. False (nothing queued): the caller runs the inverse RoPE, the quantization and wo_a as before.
bool pff_h_begin(stbl_model *m, const float *o, const float *cs, int n, int heads, int width, int rope, const void *w, int rows, int k, int group_rows) {
    const int ldx = heads * width;
    if (!pff_mode() || pff_short(n) || !g_pff.h || !pff_part(kPfpFp8n) || group_rows <= 0 || ldx % 32 || rows % group_rows || ldx != rows / group_rows * k)
        return false;
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * ldx), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (ldx / 32));
    if (!xc || !xs || !stbl_pf_fp8n_ok(w, xc, ldx, rows, k, n, group_rows)) return false;
    g_pff.enc_x = nullptr;
    if (!stbl_pf_rq_codes(o, cs, n, heads, width, rope, xc, xs, m->st)) return false;
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS h: the attention output's codes straight to wo_a (said once)\n");
    said = true;
    return true;
}
void pff_h_gemm(stbl_model *m, float *y, const void *w, const void *s, int ldx, int rows, int k, int n, bool round_out, int group_rows) {
    if (!pff_fp8n_codes(m, y, w, s, (const uint8_t *)g_pff.keep[0], (const uint8_t *)g_pff.keep[1], ldx, rows, k, n, round_out, group_rows))
        throw std::runtime_error("STBL_PF_PARTS h: wo_a refused the codes it was checked for");
    g_pff.fast++;
}
// K: pff_h_begin's checks for an output of n rows; true with the buffers its codes go into (*xc, *xs: keep 0 and 1), which pff_h_gemm then
// reads. False: the caller writes the output and goes on as before.
bool pff_h_keep(stbl_model *m, int n, int heads, int width, const void *w, int rows, int k, int group_rows, uint8_t **xc, uint8_t **xs) {
    const int ldx = heads * width;
    if (!pff_mode() || pff_short(n) || !g_pff.h || !pff_part(kPfpFp8n) || !pff_part(kPfpOutCodes) || group_rows <= 0 || ldx % 32 || rows % group_rows ||
        ldx != rows / group_rows * k)
        return false;
    *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * ldx), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (ldx / 32));
    if (!*xc || !*xs || !stbl_pf_fp8n_ok(w, *xc, ldx, rows, k, n, group_rows)) return false;
    g_pff.enc_x = nullptr;
    return true;
}

// R: pff_hc_fold (the attention side's) on x16 [n_pos][hc * dim] BF16 (pf_hbin.cu stbl_pf_hcf16), copy (not null) getting x16's rows. B / R:
// pff_hc_fold_hb with the residual from res16 (BF16) or res (FP32) and out written only when not null (stbl_pf_hbf16). False (nothing
// queued): fewer than 32 positions in modes 3 .. 6, no handle or scratch, a shape they do not take.
bool pff_hc_fold16(stbl_model *m, float *pre, float *post, float *comb, void *copy, const void *x16, const float *fn, const float *scale, const float *base,
                   int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part) {
    if (pff_short(n_pos) || !g_pff.h) return false;
    float *partial = (float *)pff_scratch(m, stbl_pf_hcf_bytes(hc, dim, n_pos));
    if (!partial) return false;
    if (pff_fold2(m, pre, post, comb, part, partial, 0, 1, 2, x16, nullptr, copy, nullptr, nullptr, nullptr, fn, scale, base, hc, dim, iters, norm_eps, hc_eps,
                  n_pos))  // G
        return true;
    if (!stbl_pf_hcf16(part, partial, copy, x16, fn, hc, dim, n_pos, m->st)) return false;
    stbl_pf_hc_mixes_only(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);
    g_pff.fast++;
    return true;
}
bool pff_hc_fold_hb16(stbl_model *m, float *pre, float *post, float *comb, float *out, void *hb, const float *x, const void *res16, const float *res,
                      const float *hp, const float *hcomb, const float *fn, const float *scale, const float *base, int hc, int dim, int iters, float norm_eps,
                      float hc_eps, int n_pos, float *part) {
    if (pff_short(n_pos) || !g_pff.h) return false;
    float *partial = (float *)pff_scratch(m, stbl_pf_hcf_bytes(hc, dim, n_pos));
    if (!partial) return false;
    if (!out && pff_fold2(m, pre, post, comb, part, partial, 1, res16 ? 1 : 0, res16 ? 3 : 1, x, res16 ? res16 : (const void *)res, nullptr, hb, hp, hcomb, fn,
                          scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos))  // G (the stream only into hb)
        return true;
    if (!stbl_pf_hbf16(part, partial, out, hb, x, res16, res, hp, hcomb, fn, hc, dim, n_pos, m->st)) return false;
    stbl_pf_hc_mixes_only(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);
    g_pff.fast++;
    return true;
}

// Q: pf_linear's FP8 path (stbl_act_quant_fp8_to into p.xqs, then pff_fp8n's mx8_enc of those values and mx8_gemm) with the quantization and
// the encoding in one pass: stbl_pf_rq_codes with no rope (mx8_rq_enc: k_act_quant_fp8's expressions, then mx8_enc's) straight into keep 0
// and 1, then mx8_gemm on them; p.xqs is not written, so only for a linear whose quantized input nothing else reads. False (nothing
// queued): the caller runs pf_linear.
bool pff_encq(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out) {
    if (l.type != DT_F8_E4M3 || !pff_mode() || pff_short(n) || !g_pff.h || !pff_part(kPfpFp8n) || !pff_part(kPfpEncQ) || l.k % 32) return false;
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * l.k), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (l.k / 32));
    if (!xc || !xs || !stbl_pf_fp8n_ok(l.w, xc, l.k, l.rows, l.k, n, 0)) return false;
    g_pff.enc_x = nullptr;  // (j: the codes go)
    if (!stbl_pf_rq_codes(x, nullptr, n, 1, l.k, 0, xc, xs, m->st)) return false;
    if (!pff_fp8n_codes(m, y, l.w, l.s, xc, xs, l.k, l.rows, l.k, n, round_out, 0))
        throw std::runtime_error("STBL_PF_PARTS Q: the FP8 linear refused the codes it was checked for");
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS Q: FP8 linears' inputs quantized straight into their codes (said once)\n");
    said = true;
    g_pff.fast++;
    return true;
}

// D (with W): pff_fp8n_codes's GEMM with its output in BF16 (y16 [n][rows]; stbl_pf_mx8w_codes16, the CTA order of stbl_pf_mx8w_codes:
// each output the BF16 that round_out leaves in FP32; T first stbl_pf_mx8d_codes's BF16 instance). False (nothing written): D or W off, a
// shape it does not take.
bool pff_codes16(stbl_model *m, void *y16, const void *w, const void *s, const uint8_t *xc, const uint8_t *xs, int ldx, int rows, int k, int n,
                 int group_rows) {
    if (!pff_part(kPfpW16) || !pff_part(kPfpMx8w) ||
        (!(pff_part(kPfpMx8d) && stbl_pf_mx8d_codes(y16, w, s, xc, xs, ldx, rows, k, n, 1, group_rows, 1, m->st) == 1) &&
         stbl_pf_mx8w_codes16(y16, w, s, xc, xs, ldx, rows, k, n, group_rows, m->st) != 1))
        return false;
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS D: W's outputs in BF16 to readers that widen them (said once)\n");
    said = true;
    return true;
}
// D: pff_encq (round_out) with the output in BF16 into y: 2 BF16 written; 1 the GEMM did not take BF16, the FP32 output written there as
// pff_encq writes it; 0 nothing queued (the caller runs pff_encq's caller's path).
int pff_encq16(stbl_model *m, const Linear &l, void *y, const float *x, int n) {
    if (l.type != DT_F8_E4M3 || !pff_mode() || pff_short(n) || !g_pff.h || !pff_part(kPfpFp8n) || !pff_part(kPfpEncQ) || l.k % 32) return 0;
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * l.k), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (l.k / 32));
    if (!xc || !xs || !stbl_pf_fp8n_ok(l.w, xc, l.k, l.rows, l.k, n, 0)) return 0;
    g_pff.enc_x = nullptr;  // (j: the codes go)
    if (!stbl_pf_rq_codes(x, nullptr, n, 1, l.k, 0, xc, xs, m->st)) return 0;
    g_pff.fast++;
    if (pff_codes16(m, y, l.w, l.s, xc, xs, l.k, l.rows, l.k, n, 0)) return 2;
    if (!pff_fp8n_codes(m, (float *)y, l.w, l.s, xc, xs, l.k, l.rows, l.k, n, true, 0))
        throw std::runtime_error("STBL_PF_PARTS Q: the FP8 linear refused the codes it was checked for");
    return 1;
}
// D: pff_h_gemm (round_out) with the output in BF16 into y: 2 BF16 written; 1 the FP32 output written there as pff_h_gemm writes it.
int pff_h_gemm16(stbl_model *m, void *y, const void *w, const void *s, int ldx, int rows, int k, int n, int group_rows) {
    if (pff_codes16(m, y, w, s, (const uint8_t *)g_pff.keep[0], (const uint8_t *)g_pff.keep[1], ldx, rows, k, n, group_rows)) {
        g_pff.fast++;
        return 2;
    }
    pff_h_gemm(m, (float *)y, w, s, ldx, rows, k, n, true, group_rows);
    return 1;
}
// D: whether pff_encq_in16 takes linear l's n BF16 input rows, with the room keep 0 and 1 have now (nothing allocated, nothing queued).
bool pff_encq16_ok(stbl_model *m, const Linear &l, int n) {
    return l.type == DT_F8_E4M3 && pff_mode() && !pff_short(n) && g_pff.h && pff_part(kPfpFp8n) && pff_part(kPfpEncQ) && pff_part(kPfpMx8w) &&
           pff_part(kPfpW16) && l.k % 32 == 0 && g_pff.keep[0] && g_pff.keep[1] && g_pff.keep_cap[0] >= (size_t)n * l.k &&
           g_pff.keep_cap[1] >= (size_t)n * (l.k / 32) && stbl_pf_fp8n_ok(l.w, g_pff.keep[0], l.k, l.rows, l.k, n, 0);
}
// D: pff_encq on x16 [n][l.k] BF16 (stbl_pf_w16_rq: stbl_pf_rq_codes's codes of the same values), the output in FP32 as pff_encq's. False
// (nothing queued): pff_encq16_ok's.
bool pff_encq_in16(stbl_model *m, const Linear &l, float *y, const void *x16, int n, bool round_out) {
    if (!pff_encq16_ok(m, l, n)) return false;
    uint8_t *xc = (uint8_t *)g_pff.keep[0], *xs = (uint8_t *)g_pff.keep[1];
    g_pff.enc_x = nullptr;  // (j: the codes go)
    if (!stbl_pf_w16_rq(x16, n, l.k, xc, xs, m->st)) return false;
    if (!pff_fp8n_codes(m, y, l.w, l.s, xc, xs, l.k, l.rows, l.k, n, round_out, 0))
        throw std::runtime_error("STBL_PF_PARTS D: the FP8 linear refused the codes it was checked for");
    g_pff.fast++;
    return true;
}
// E: the SwiGLU of g16 and u16 [n][l.k] (BF16, pff_pair16's) straight into FP8 linear l's input codes (stbl_pf_w16_swiglu_rq: the codes
// pff_encq takes of stbl_pf_w16_swiglu's output), then l into y (FP32, round_out). False (nothing queued): the part off, or pff_encq's checks.
bool pff_swiglu_linear(stbl_model *m, const Linear &l, float *y, const void *g16, const void *u16, float limit, int n) {
    if (!pff_part(kPfpEncPass) || l.type != DT_F8_E4M3 || !pff_mode() || pff_short(n) || !g_pff.h || !pff_part(kPfpFp8n) || !pff_part(kPfpEncQ) || l.k % 32)
        return false;
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * l.k), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (l.k / 32));
    if (!xc || !xs || !stbl_pf_fp8n_ok(l.w, xc, l.k, l.rows, l.k, n, 0)) return false;
    g_pff.enc_x = nullptr;  // (j: the codes go)
    if (!stbl_pf_w16_swiglu_rq(g16, u16, limit, n, l.k, xc, xs, m->st)) return false;
    if (!pff_fp8n_codes(m, y, l.w, l.s, xc, xs, l.k, l.rows, l.k, n, true, 0))
        throw std::runtime_error("STBL_PF_PARTS E: the FP8 linear refused the codes it was checked for");
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS E: the shared expert's SwiGLU straight into w2's codes (said once)\n");
    said = true;
    g_pff.fast++;
    return true;
}
// E: pff_h_gemm16, then FP8 linear l on its rows (pff_encq_in16), wo_a's GEMM writing l's input codes itself (stbl_pf_mx8d_rq) into room
// [n][rows] and the scale bytes after it (n * rows * 33 / 32 bytes; not keep 0 and 1, which hold wo_a's own input). False (nothing queued).
bool pff_h_gemm_rq(stbl_model *m, const Linear &l, void *room, const void *w, const void *s, int ldx, int rows, int k, int n, int group_rows) {
    if (!pff_part(kPfpEncPass) || !pff_part(kPfpMx8d) || rows != l.k || !pff_encq16_ok(m, l, n) || !stbl_pf_fp8n_ok(l.w, room, l.k, l.rows, l.k, n, 0) ||
        !stbl_pf_mx8d_rq((uint8_t *)room, w, s, (const uint8_t *)g_pff.keep[0], (const uint8_t *)g_pff.keep[1], ldx, rows, k, n, group_rows, m->st))
        return false;
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS E: wo_a's GEMM writes wo_b's input codes (said once)\n");
    said = true;
    g_pff.fast++;
    return true;
}
void pff_rq_linear(stbl_model *m, const Linear &l, float *y, const void *room, int n) {
    const uint8_t *xc = (const uint8_t *)room;
    if (!pff_fp8n_codes(m, y, l.w, l.s, xc, xc + (size_t)n * l.k, l.k, l.rows, l.k, n, true, 0))
        throw std::runtime_error("STBL_PF_PARTS E: the FP8 linear refused the codes it was checked for");
    g_pff.fast++;
}
// D: two FP8 linears on the same FP8-quantized input x [n][k] (the shared expert's w1 and w3, round_out), one encoding (stbl_pf_w16_enc, as j)
// and their outputs in BF16 into g16 and u16. X: xc0 / xs0 not null, x's codes and scales [n][k], [n][k / 32] by the same expressions (the routed
// experts', kernels_pfkxr.cu), read as they are: no encoding here. False (nothing written there): the caller runs them as before.
bool pff_pair16(stbl_model *m, const Linear &l1, const Linear &l3, void *g16, void *u16, const float *x, int n, const uint8_t *xc0 = nullptr,
                const uint8_t *xs0 = nullptr) {
    if (!pff_part(kPfpW16) || !pff_part(kPfpMx8w) || !pff_part(kPfpFp8n) || !pff_mode() || pff_short(n) || !g_pff.h || l1.type != DT_F8_E4M3 ||
        l3.type != DT_F8_E4M3 || l1.k != l3.k || l1.rows != l3.rows || l1.k % 32 || l1.rows % 32)
        return false;
    const int k = l1.k;
    if (xc0 && xs0) {  // X: the routed experts' codes
        g_pff.enc_x = nullptr, g_pff.again = nullptr;  // (j: keep 0 and 1 not read here)
        if (!pff_codes16(m, g16, l1.w, l1.s, xc0, xs0, k, l1.rows, k, n, 0)) return false;
        if (!pff_codes16(m, u16, l3.w, l3.s, xc0, xs0, k, l3.rows, k, n, 0))
            throw std::runtime_error("STBL_PF_PARTS D: the second FP8 linear refused the shape the first took");
        static bool said = false;
        if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS X: the shared expert's w1 and w3 on the routed experts' input codes (said once)\n");
        said = true;
        g_pff.fast += 2;
        return true;
    }
    uint8_t *xc = (uint8_t *)pff_keep(m, 0, (size_t)n * k), *xs = (uint8_t *)pff_keep(m, 1, (size_t)n * (k / 32));
    if (!xc || !xs) return false;
    g_pff.enc_x = nullptr, g_pff.again = nullptr;  // (j: the codes go)
    stbl_pf_w16_enc(x, xc, xs, (int)((size_t)n * k / 32), m->st);
    if (!pff_codes16(m, g16, l1.w, l1.s, xc, xs, k, l1.rows, k, n, 0)) return false;
    if (!pff_codes16(m, u16, l3.w, l3.s, xc, xs, k, l3.rows, k, n, 0))
        throw std::runtime_error("STBL_PF_PARTS D: the second FP8 linear refused the shape the first took");
    g_pff.fast += 2;
    return true;
}

// t: pff_hc_fold with res (the FFN side), hb [n_pos][hc * dim] = bf16(out) written too (stbl_pf_hcf_hb). False (nothing queued): as pff_hc_fold.
bool pff_hc_fold_hb(stbl_model *m, float *pre, float *post, float *comb, float *out, void *hb, const float *x, const float *res, const float *hp,
                    const float *hcomb, const float *fn, const float *scale, const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps,
                    int n_pos, float *part) {
    if (pff_short(n_pos) || !g_pff.h) return false;
    float *partial = (float *)pff_scratch(m, stbl_pf_hcf_bytes(hc, dim, n_pos));
    if (!partial || !stbl_pf_hcf_hb(part, partial, out, hb, x, res, hp, hcomb, fn, hc, dim, n_pos, m->st)) return false;
    stbl_pf_hc_mixes_only(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps, n_pos, m->st);
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS t: the FFN side's fold writes hb (said once)\n");
    said = true;
    g_pff.fast++;
    return true;
}

// y [n][E] = layer l's router (gate16 BF16 as it is, or gate_w F32 as it is) times x [n][dim] (BF16 values), not rounded: a BF16
// GEMM, or an FP32 GEMM on an F32 router. False (nothing queued): fewer than 32 positions, or no cuBLAS handle.
bool pff_router_gemm(stbl_model *m, const Layer &l, float *y, const float *x, int E, int dim, int n) {
    if (n < 32 || !g_pff.h) return false;
    if (l.gate16) pff_gemm16(m, l.gate16, E, dim, y, x, dim, n, false);
    else pff_gemm32(m, l.gate_w, E, dim, y, x, dim, n, false);
    return true;
}

// STBL_PF_ROUTE_DIAG=1 (only reports: the routing used is the exact router's): each sub-chunk's router also as an FP32 GEMM on its
// weights widened to F32 (exact) and, for a BF16 router, as a BF16 GEMM (pff_router_gemm's), both through the model's score function;
// per layer and pass a line: the exact scores' margin between the K-th and the (K+1)-th of score + bias (its 0.1, 1 and 50th
// percentiles and minimum), and per GEMM the largest |score difference|, the rows whose margin is at most twice their largest
// difference (where a flip can happen), the rows whose expert set differs, those whose set is the same but its rank order is not,
// and the largest routing weight difference over the rows of the same set.
bool pff_route_diag_on() {
    static const bool on = [] { const char *e = getenv("STBL_PF_ROUTE_DIAG"); return e && e[0] && strcmp(e, "0"); }();
    return on;
}
struct PffRouteDiag {
    int il = -1, p0 = 0;
    std::vector<float> margin;
    struct Way {
        bool on = false;
        double dmax = 0, wmax = 0;
        long close = 0, sets = 0, orders = 0;
    } way[2];
};
PffRouteDiag g_prd;

void pff_route_diag_flush() {
    PffRouteDiag &d = g_prd;
    if (d.il < 0) return;
    std::vector<float> s = d.margin;
    std::sort(s.begin(), s.end());
    auto at = [&](double q) { return s.empty() ? 0.0 : (double)s[(size_t)(q * (s.size() - 1))]; };
    fprintf(stderr, "stbl: STBL_PF_ROUTE_DIAG: layer %d, pass at %d, %zu rows: margin p0.1 %.4g p1 %.4g p50 %.4g min %.4g", d.il, d.p0, s.size(),
            at(0.001), at(0.01), at(0.5), at(0.0));
    const char *nm[2] = {"fp32 GEMM", "bf16 GEMM"};
    for (int w = 0; w < 2; w++) {
        const PffRouteDiag::Way &v = d.way[w];
        if (!v.on) fprintf(stderr, "; %s: none (an F32 router)", nm[w]);
        else fprintf(stderr, "; %s: max|ds| %.4g, margin <= 2|ds| %ld, set flips %ld, order flips %ld, max|dw| %.4g", nm[w], v.dmax, v.close, v.sets, v.orders,
                     v.wmax);
    }
    fprintf(stderr, "\n");
    d = PffRouteDiag();
}

// x: the routers' input [n][dim]; exact: the exact router's scores [n][E] (route_scores done), as the pass uses them.
void pff_route_diag(stbl_model *m, const Layer &l, int il, const float *x, const float *exact, int n) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, dim = c.dim;
    if (g_prd.il != il) pff_route_diag_flush(), g_prd.il = il, g_prd.p0 = m->pos;
    if (!g_pff.h) {  // (an exact pass: cuBLAS for the diagnostic only, as pff_check)
        if (cublasCreate(&g_pff.h) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("STBL_PF_ROUTE_DIAG: cuBLAS did not start");
        stbl_ledger_on_idle(pff_idle);
    }
    const size_t wn = l.gate16 ? (size_t)E * dim : 0, yn = (size_t)n * E;
    float *buf = (float *)pff_scratch(m, (wn + 2 * yn) * 4);
    if (!buf) throw std::runtime_error("STBL_PF_ROUTE_DIAG: no device memory for its scratch");
    const float *w32 = l.gate16 ? buf : l.gate_w;
    float *y[2] = {buf + wn, buf + wn + yn};
    if (l.gate16) k_pff_bf16_f32<<<(unsigned)((wn + 255) / 256), 256, 0, m->st>>>(buf, (const __nv_bfloat16 *)l.gate16, wn);
    pff_sgemm_strict(m, w32, E, dim, y[0], E, x, dim, n);
    if (l.gate16) pff_gemm16(m, l.gate16, E, dim, y[1], x, dim, n, false);
    const int ways = l.gate16 ? 2 : 1;
    std::vector<float> h[3];
    for (int w = 0; w < ways; w++) route_scores(c.router, y[w], (int)yn, m->st);
    h[0].resize(yn);
    CK(cudaMemcpyAsync(h[0].data(), exact, yn * 4, cudaMemcpyDeviceToHost, m->st));
    for (int w = 0; w < ways; w++) {
        h[w + 1].resize(yn);
        CK(cudaMemcpyAsync(h[w + 1].data(), y[w], yn * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(cudaStreamSynchronize(m->st));
    const std::vector<float> &bias = l.bias_h;
    for (int j = 0; j < n; j++) {
        const float *se = h[0].data() + (size_t)j * E;
        const std::vector<int> oe = route_topk(c.router, se, bias, E, K), k1 = top_k(se, bias, E, K + 1);
        const float margin = (se[k1[K - 1]] + bias[k1[K - 1]]) - (se[k1[K]] + bias[k1[K]]);
        g_prd.margin.push_back(margin);
        const float sume = route_sum(c.router, se, oe.data(), K);
        std::vector<int> se_set(oe);
        std::sort(se_set.begin(), se_set.end());
        for (int w = 0; w < ways; w++) {
            PffRouteDiag::Way &v = g_prd.way[w];
            v.on = true;
            const float *sa = h[w + 1].data() + (size_t)j * E;
            double d = 0;
            for (int e = 0; e < E; e++) d = std::max(d, (double)fabsf(sa[e] - se[e]));
            v.dmax = std::max(v.dmax, d);
            if (margin <= 2 * d) v.close++;
            const std::vector<int> oa = route_topk(c.router, sa, bias, E, K);
            std::vector<int> sa_set(oa);
            std::sort(sa_set.begin(), sa_set.end());
            if (sa_set != se_set) {
                v.sets++;
                continue;
            }
            if (oa != oe) v.orders++;
            const float suma = route_sum(c.router, sa, oa.data(), K);
            for (int i = 0; i < K; i++) {
                const int e = oe[i];
                v.wmax = std::max(v.wmax, (double)fabsf(route_weight(c.router, sa[e], suma) - route_weight(c.router, se[e], sume)));
            }
        }
    }
}
// STBL_PF_PARTS 1: the routed experts' output rows rows [cnt] (position * K + rank) of eo [.][width] (BF16) zeroed: the pairs the part
// leaves out (no expert writes them; the sum adds their zeros, which leaves each kept term's sum as it is).
void pff_zero_pairs(stbl_model *m, uint16_t *eo, const std::vector<int> &rows, int width) {
    if (rows.empty()) return;
    if (rows.size() > g_pff.drop_cap) {
        CK(cudaStreamSynchronize(m->st));
        if (g_pff.drop) CK((cudaFree)(g_pff.drop));
        g_pff.drop_cap = rows.size();
        CK((cudaMalloc)(&g_pff.drop, g_pff.drop_cap * sizeof(int)));  // (the process's, as pff_x16's: pff_idle frees it)
    }
    CK(cudaMemcpyAsync(g_pff.drop, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice, m->st));
    stbl_pf_zero_rows(eo, g_pff.drop, (int)rows.size(), width, m->st);
    CK(cudaStreamSynchronize(m->st));  // (rows is pageable and goes when the caller returns)
}
#else  // built without the headers: the mode is refused, everything else runs as before
double pff_load_reserve_gib() { return 0; }  // (a fast mode fails the prefill here)
void pff_set(int mode) {
    pff_valid(mode);
    if (mode > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
}
int pff_mode() {
    static const int env = [] { const char *e = getenv("STBL_PF_FAST"); return e && e[0] ? atoi(e) : 0; }();
    pff_valid(env);
    if (env > 0) throw std::runtime_error("STBL_PF_FAST: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
    return 0;
}
void pff_start() { pff_mode(); }
uint64_t pff_unspent(double) { return 0; }
uint64_t pff_parts() {  // (only the exact parts: pff_mode refuses a fast mode here, and STBL_PF_PARTS needs one)
    if (pff_parts_env() >= 0) throw std::runtime_error("STBL_PF_PARTS: " "this build has no fast prefill: cublas_v2.h was not found when it was compiled");
    pff_mode();
    return kPfEng & ~pff_plain_env();
}
bool pff_part(uint64_t bit) { return (pff_parts() & bit) != 0; }
void pff_layer(stbl_model *) { pff_mode(); }  // (each layer of a pass comes here: a fast mode asked of this build fails the prefill, it is not ignored)
void *pff_take(size_t) { return nullptr; }
bool pff_linear(stbl_model *, const Linear &, float *, const float *, int, bool) { return false; }
bool pff_grouped_fp8(stbl_model *, float *, const void *, const void *, const float *, int, int, int, int, int, bool, int) { return false; }
template <class Dec>
bool pff_w16(stbl_model *, const void *, const void *, const void *, const void *, const uint16_t *, int, int, float *, const float *, int, int, bool,
             Dec &&) {
    return false;
}
bool pff_bf16(stbl_model *, const void *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_wv12(stbl_model *, const void *, const void *, const uint16_t *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_f11(stbl_model *, const void *, int, int, float *, const float *, int, int, bool) { return false; }
bool pff_mx8(stbl_model *, const void *, const void *, int, int, float *, const uint8_t *, const uint8_t *, int, bool) { return false; }
bool pff_tc_items(stbl_model *, int, const uint8_t *const *, uint64_t, const int *, const int *, const float *, const int *, int, int, int, float *,
                  int, bool, const uint16_t * = nullptr) {
    return false;
}
void *pff_scratch(stbl_model *, size_t) { return nullptr; }
void pff_check(stbl_model *, const Linear &, const float *, const float *, int, bool) {}
bool pff_hc_mixes(stbl_model *, float *, float *, float *, const float *, const float *, const float *, const float *, int, int, int, float, float, int,
                  float *) {
    return false;
}
bool pff_hc_fold(stbl_model *, float *, float *, float *, float *, const float *, const float *, const float *, const float *, const float *, const float *,
                 const float *, int, int, int, float, float, int, float *) {
    return false;
}
bool pff_router_gemm(stbl_model *, const Layer &, float *, const float *, int, int, int) { return false; }
void *pff_keep(stbl_model *, int, size_t) { return nullptr; }
bool pff_fp8n(stbl_model *, float *, const void *, const void *, const float *, int, int, int, int, bool, int) { return false; }
void pff_enc_mark() {}
void pff_again(const float *) {}
bool pff_h_begin(stbl_model *, const float *, const float *, int, int, int, int, const void *, int, int, int) { return false; }
void pff_h_gemm(stbl_model *, float *, const void *, const void *, int, int, int, int, bool, int) {}
bool pff_h_keep(stbl_model *, int, int, int, const void *, int, int, int, uint8_t **, uint8_t **) { return false; }
bool pff_encq(stbl_model *, const Linear &, float *, const float *, int, bool) { return false; }
void pff_x16_keep(const float *) {}
int pff_encq16(stbl_model *, const Linear &, void *, const float *, int) { return 0; }
int pff_h_gemm16(stbl_model *, void *, const void *, const void *, int, int, int, int, int) { return 0; }
bool pff_encq16_ok(stbl_model *, const Linear &, int) { return false; }
bool pff_encq_in16(stbl_model *, const Linear &, float *, const void *, int, bool) { return false; }
bool pff_swiglu_linear(stbl_model *, const Linear &, float *, const void *, const void *, float, int) { return false; }
bool pff_h_gemm_rq(stbl_model *, const Linear &, void *, const void *, const void *, int, int, int, int, int) { return false; }
void pff_rq_linear(stbl_model *, const Linear &, float *, const void *, int) {}
bool pff_pair16(stbl_model *, const Linear &, const Linear &, void *, void *, const float *, int, const uint8_t * = nullptr, const uint8_t * = nullptr) {
    return false;
}
bool pff_fold2_post(stbl_model *, float *, float *, float *, float *, const void *, const float *, const void *, void *, const float *, const float *, const float *,
                    const float *, const float *, int, int, int, int, float, float, int) {
    return false;
}
bool pff_hc_fold16(stbl_model *, float *, float *, float *, void *, const void *, const float *, const float *, const float *, int, int, int, float, float,
                   int, float *) {
    return false;
}
bool pff_hc_fold_hb16(stbl_model *, float *, float *, float *, float *, void *, const float *, const void *, const float *, const float *, const float *,
                      const float *, const float *, const float *, int, int, int, float, float, int, float *) {
    return false;
}
bool pff_hc_fold_hb(stbl_model *, float *, float *, float *, float *, void *, const float *, const float *, const float *, const float *, const float *,
                    const float *, const float *, int, int, int, float, float, int, float *) {
    return false;
}
bool pff_route_diag_on() {
    static const bool on = [] { const char *e = getenv("STBL_PF_ROUTE_DIAG"); return e && e[0] && strcmp(e, "0"); }();
    if (on) throw std::runtime_error("STBL_PF_ROUTE_DIAG: " "this build has no cuBLAS: cublas_v2.h was not found when it was compiled");
    return false;
}
void pff_route_diag(stbl_model *, const Layer &, int, const float *, const float *, int) {}
void pff_route_diag_flush() {}
void pff_zero_pairs(stbl_model *, uint16_t *, const std::vector<int> &, int) {}
#endif

// STBL_PF_PARTS 1 (core/prefill_pass.cu): the ranks every position of a layer keeps for sure, k0 = kPfK0; K (every rank: the part off,
// kPfK0 not below K, or a split pass -- cluster support, whose worker routes its own pairs) otherwise. With k0 below K, a layer's key rows --
// the request's last kPfKeyRows positions and the context's first kPfKeyRows (pff_key_row) -- keep all their routed experts, and every row
// the ones those hold; a row's kept experts are weighted as it routes them (the left-out ones' weight dropped), not over the kept ones
// (core/prefill_pass.cu pf_route_less).
constexpr int kPfK0 = 2, kPfKeyRows = 32;
// part 1's key rows: is position q of a request ending at end one of them
bool pff_key_row(int64_t q, int64_t end) { return q >= end - kPfKeyRows || q < kPfKeyRows; }

int pff_k0(int K, bool split) {
    if (!pff_part(kPfpOea)) return K;
    static bool said = false;
    if (!said)
        fprintf(stderr, "stbl: STBL_PF_PARTS 1: each position's top %d of its %d routed experts%s (said once)\n", kPfK0, K,
                split ? ": not in a split pass, whose worker routes its pairs" : kPfK0 >= K ? ": all of them"
                : ", the later ones some position's top holds, and the two ends' 32 positions all of theirs");
    said = true;
    return split || kPfK0 >= K ? K : kPfK0;
}

// STBL_PF_PARTS 3 (models/deepseek_v41): the index picks a query of the prefill's attention takes, the top kPfTopPicks (at most dflt, the
// model's); dflt without the part.
constexpr int kPfTopPicks = 256;
int pff_ktop(int dflt) {
    if (!pff_part(kPfpTop)) return dflt;
    const int k = std::min(kPfTopPicks, dflt);
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS 3: the prefill's attention takes the top %d of the %d index picks (said once)\n", k, dflt);
    said = true;
    return k;
}

// The load (core/engine_load.cu, a model with the layer-wise prefill): a part of 1, 3 that STBL_PF_PARTS names, or that the mode STBL_PF_FAST
// asks for takes (11, 12), and this model does not have is said once (the mode runs without it). A value of STBL_PF_PARTS, STBL_PF_PLAIN or
// STBL_PF_FAST that is refused is the first prefill's to refuse.
void pff_parts_note(stbl_model *m) {
    static bool said = false;
    uint64_t b = 0;
    try {
        const int64_t e = pff_parts_env();
        const char *f = getenv("STBL_PF_FAST");
        const int mode = f && f[0] ? atoi(f) : 0;
        if (said || (e < 0 && mode < 11) || mode > kPfModeMax) return;
        b = (e >= 0 ? (uint64_t)e : mode >= 12 ? kPfpOea | kPfpTop : kPfpOea) & ~pff_plain_env();
    } catch (const std::exception &) {
        return;
    }
    said = true;
    bool moe = false;
    for (int il = 0; il < m->c.layers; il++) moe = moe || m->L[il].kind == LayerKind::kMoE;
    if (!moe && (b & kPfpOea))
        fprintf(stderr, "stbl: STBL_PF_PARTS 1: %s has no routed experts; the mode runs without it\n", m->recipe->name());
    if ((b & kPfpTop) && strcmp(m->recipe->name(), "deepseek_v41"))
        fprintf(stderr, "stbl: STBL_PF_PARTS 3: %s has no index picks (DeepSeek-V4.1's sparse attention); the mode runs without it\n", m->recipe->name());
}

// STBL_PF_PARTS y: rows tokens[0 .. n) of the embedding table on the drive into dst (row j at j times the row's bytes), each by row_read
// as the plain loop reads it, on up to 16 threads (a new process reads them from the drive: the load drops the shards' page cache, and one
// read after another took about 0.9 s of a 15,834-position prompt). False: a read failed.
bool pff_emb_rows(stbl_model *m, const int *tokens, int n, uint8_t *dst) {
    const size_t row = (size_t)m->emb.bytes[0] + m->emb.bytes[1];
    std::atomic<int> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (int j; ok && (j = next++) < n;)
            if (!row_read(m->emb, (uint64_t)tokens[j], dst + (size_t)j * row)) ok = false;
    };
    const int th = std::min(16, (n + 15) / 16);
    run_pool(th, work);
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS y: %d embedding rows on %d threads (said once)\n", n, th);
    said = true;
    return ok;
}

// STBL_PF_PIECE=<rows> (modes from 1; not set: kPfPiece8 with f, from mode 8; else 0): the rows a piece of a sub-chunk's row-by-row steps takes
// (models/deepseek_v41/prefill_dense.cu pf_front), when fewer than the sub-chunk's sn; 0 otherwise (the steps over the whole sub-chunk).
// With f pieces change no bit (its fold sums each row alone); without it m's strict FP32 GEMM would see the piece's rows.
constexpr int kPfPiece8 = 256;
int pff_piece(int sn) {
    static const int env = [] { const char *e = getenv("STBL_PF_PIECE"); return e && e[0] ? std::max(0, atoi(e)) : -1; }();
    const int rows = env >= 0 ? env : pff_part(kPfpFold) ? kPfPiece8 : 0;
    if (!(rows > 0 && rows < sn && pff_mode() > 0)) return 0;
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PIECE=%d: a sub-chunk's row-by-row steps in pieces (a sub-chunk of %d, said once)\n", rows, sn);
    said = true;
    return rows;
}

// With e, the threads that read a pass's Engram rows: STBL_PF_ENGRAM_THREADS=<n> (1 .. 512), else kPfEngramThreads (another value: dflt,
// RowBatch's 64). The same bytes either way. kPfEngramThreads: on a DGX Spark (GB10, its internal NVMe drive) a cold 15,834-position prompt of
// DeepSeek-V4.1 read its 565,051 distinct rows as fast on 128 threads as on 256 (prefill 25.56 / 25.58 s, 64 threads 27.22 s): the row reads
// queue on the threads, and a thread that waits for the drive takes no compute.
constexpr int kPfEngramThreads = 128;
int pff_engram_threads(int dflt) {
    static const int n = [] { const char *e = getenv("STBL_PF_ENGRAM_THREADS"); return e && e[0] ? atoi(e) : kPfEngramThreads; }();
    if (n < 1 || n > 512) return dflt;
    static bool said = false;
    if (!said) fprintf(stderr, "stbl: STBL_PF_PARTS e: a pass's Engram rows read on %d threads%s (said once)\n", n, getenv("STBL_PF_ENGRAM_THREADS") ? " (STBL_PF_ENGRAM_THREADS)" : "");
    said = true;
    return n;
}
