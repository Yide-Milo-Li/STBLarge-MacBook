// split_engine.py: stbl/model.cu lines 288-370, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// bytes of an expert segment's codes at off and their sbytes scales at soff (file fd; sbytes 0: none): copied to dst and
// sdst as read
struct Piece {
    uint8_t *dst;
    int fd;
    uint64_t off, bytes, soff;
    int16_t layer = -1, e = -1;  // the expert it belongs to (STBL_TRACE)
    uint8_t *sdst = nullptr;
    bool nur = false;  // STBL_NURSERY: dst / sdst are in a nursery slot, at the file's offset within the 4 KiB page: read there
    int8_t mat = 0;    // its matrix: 0 gate, 1 up, 2 down (STBL_EXPERT_EARLY)
    bool dir = false;  // STBL_DIRECT_SLOT: dst / sdst are in a host NUMA cache slot: read straight there, nothing to copy
    uint64_t sbytes = 0;  // scale bytes (bytes / the segment's sdiv)
    const uint8_t *shost = nullptr;  // resident companion scales (ExpSeg::cs_bytes): sbytes copied from here to sdst once the
                                     // codes are in, instead of read from the file
};

// STBL_PREFETCH: a background read of a guessed expert into its cache slot. Its pieces are spread over
// all prefetch readers, so one expert lands as fast as a demand read would.
struct PfJob {
    int layer, e;
    std::vector<Piece> ps;
    std::atomic<int> state{0};  // 0 queued, 1 reading, 2 landed, 3 cancelled, 4 failed (none of its pieces in flight), 5 taken on demand, 6 abandoned
    std::atomic<int> done{0};   // pieces landed
    bool bg = false;            // background class (STBL_DS_NOWAIT's draft experts)
    int inflight = 0, slot = -1;  // STBL_PF_ABANDON (under pf_mu): pieces being read or copied; the cache slot
    bool spec = false;          // STBL_SPEC_PF: issued from the stall-time guess
    std::atomic<bool> urgent{false};  // STBL_PF_DEFER: its layer routed it, so its pieces land at once
    bool nur = false;           // STBL_NURSERY: slot is a nursery slot
    std::atomic<int> gu_done{0};  // STBL_EXPERT_EARLY: gate / up pieces landed; negative: a piece failed
    int8_t bk = -1;             // STBL_PF_ADAPT: bucket (source x rank band x positions)
    bool seen = false;          // STBL_PF_ADAPT: counted at its layer's routing
    std::atomic<uint64_t> rd{0};  // stbl_io_bytes: bytes read and not yet given to a fate (pf_piece_read / pf_fate)
    std::atomic<int> fate{0};     // stbl_io_bytes: 0 not yet known, 1 its layer routed it (used), 2 its layer did not (wasted)
    uint64_t seq = 0;             // STBL_PF_NOPRIO: its place in the order pieces were queued (Uring::qseq)
    // stbl_guess_stats: which guesses asked for it (bit 0 the next layer's router / lens guess, bit 1 the stall-time guess,
    // bit 2 the guess two layers ahead), its rank band, counted at its layer's routing, when it was issued
    uint8_t src = 0;
    int8_t band = 0;
    bool gseen = false;
    std::chrono::steady_clock::time_point t_iss;
};

// stbl_io_bytes: the drive's bytes by class (process-wide, since the library loaded; the row tables' reads have no model at
// hand). Classes 0 .. kIoPrefill partition the counted reads; kIoPfUsed / kIoPfWasted split the main model's prefetch class
// by fate. Each count is one relaxed atomic add per completed read.
enum IoClass { kIoDemand, kIoPrefetch, kIoBackground, kIoDraft, kIoRows, kIoPrefill, kIoPfUsed, kIoPfWasted, kIoN };
struct IoStats {
    std::atomic<uint64_t> b[kIoN]{};
    std::atomic<int> prefill{0};  // inside stbl_prefill: every read counts as kIoPrefill
    void read(int k, uint64_t n) {
        if (prefill.load(std::memory_order_relaxed)) k = kIoPrefill;
        b[k].fetch_add(n, std::memory_order_relaxed);
    }
};
IoStats g_io;

// STBL_URING: a piece to read, for a read_pieces call (left / ok) or a prefetch job.
struct UrReq {
    Piece pc{};
    std::atomic<int> *left = nullptr;
    std::atomic<bool> *ok = nullptr;
    std::shared_ptr<PfJob> job;
    bool bg = false;
    bool counted = true;  // in pf_busy / bg_busy (not once staged)
    std::atomic<int> *left2 = nullptr;  // STBL_EXPERT_EARLY: its expert's pieces not yet landed
    std::atomic<int> *left3 = nullptr;  // STBL_EXPERT_EARLY: its expert's gate / up pieces not yet landed
    bool dem = false;     // STBL_PF_PROMOTE: a prefetch piece in the demand class (in demand_busy)
    uint64_t seq = 0;     // STBL_PF_NOPRIO: a demand piece's place in the order pieces were queued (a promoted one: its job's)
};

// STBL_URING: the ring, one pinned stage + copy stream per piece in flight (0 free, 1 reading, 2 copying); a piece is
// two reads (codes, scales), then their copies into the slot.
struct Uring {
    int fd = -1;
    unsigned *sq_tail = nullptr, *sq_mask = nullptr, *sq_arr = nullptr, *cq_head = nullptr, *cq_tail = nullptr,
             *cq_mask = nullptr;
    io_uring_sqe *sqes = nullptr;
    io_uring_cqe *cqes = nullptr;
    bool fixed = false;  // stages registered (IORING_OP_READ_FIXED)
    int nur_buf = -1;    // STBL_NURSERY: the nursery chunks registered too, as buffers nur_buf.. (STBL_NURSERY_FIXED=0: not)
    struct Buf {
        uint8_t *stage = nullptr;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        int state = 0, reads = 0;  // reads still in flight
        uint64_t got = 0;          // bytes its reads returned (stbl_io_bytes)
        bool bad = false;
        uint64_t need[6] = {};  // bytes each read must return (STBL_DIRECT_SLOT: up to 6 reads per piece)
        uint8_t *fdst[4] = {};  // STBL_DIRECT_SLOT: the unaligned head / tail bytes, read into the stage and copied by the CPU
        const uint8_t *fsrc[4] = {};
        uint32_t flen[4] = {};
        int nf = 0;
        const uint8_t *src[2] = {};
        UrReq rq;
    };
    std::vector<Buf> b;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<UrReq> demand;
    int demand_busy = 0;  // demand pieces reading or copying
    int spin = 0;         // STBL_IO_SPIN
    int cpu = -1;         // STBL_IO_CPU
    int pf_busy = 0, pf_max = 0;  // prefetch pieces reading or copying (reader thread only), and the cap
    int bg_busy = 0, bg_max = 2, with_demand = 0;  // background pieces busy and cap; prefetch pieces allowed beside demand
    unsigned sq_n = 0;       // submission ring entries
    int depth = 0;           // stages reading at most (STBL_PF_DEFER: the rest hold staged pieces, state 3)
    std::deque<int> staged;  // STBL_PF_DEFER: stages holding a read prefetch piece not yet copied, oldest first
    bool stop = false;
    std::thread th;
    bool noprio = false;              // STBL_PF_NOPRIO
    std::atomic<uint64_t> qseq{0};    // demand pieces and prefetch jobs numbered as queued (seq)
    // stbl_pf_disposition: uring_next's checks stopped at a prefetch cap (whether or not a prefetch piece was queued: no
    // lock is taken to look): demand pieces busy with STBL_PF_WITH_DEMAND prefetch pieces, STBL_URING_PF prefetch pieces busy
    std::atomic<uint64_t> held_wd{0}, held_max{0};
};

struct PfTmp;  // STBL_PF_DEVTMP (core/pf_devtmp.cu; stbl_model::pft)
