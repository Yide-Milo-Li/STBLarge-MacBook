// split_engine.py: stbl/model.cu lines 3319-3330, moved verbatim (S1 of the generic-engine migration).
// The row tables' reads (core/row_table.h; S5). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace.

// Row `row` of table t into dst (its bytes, then its companion's) through the buffered descriptors.
bool row_read(const RowTable &t, uint64_t row, uint8_t *dst) {
    for (int r = 0; r < 2 && t.bytes[r]; r++) {
        if (pread(t.fd[r], dst + (r ? t.bytes[0] : 0), t.bytes[r], (off_t)t.at(r, row)) != (ssize_t)t.bytes[r]) return false;
        g_io.read(kIoRows, t.bytes[r]);
    }
    return true;
}

// Part r of row `row` (0 its bytes, 1 its companion's) into dst: with a bounce buffer (8 KiB, page aligned) and an O_DIRECT
// descriptor as the A-aligned blocks around it (no page cache); without, or when that read fails, through the buffered one.
bool row_part_read(const RowTable &t, int r, uint64_t row, uint8_t *dst, uint8_t *bounce, uint64_t A) {
    const uint64_t off = t.at(r, row), len = t.bytes[r];
    if (bounce && t.dfd[r] >= 0) {
        const uint64_t a0 = off / A * A, a1 = (off + len + A - 1) / A * A;
        if (a1 - a0 <= 8192) {
            const ssize_t n = pread(t.dfd[r], bounce, a1 - a0, (off_t)a0);
            if (n > 0) g_io.read(kIoRows, (uint64_t)n);
            if (n >= (ssize_t)(off + len - a0)) {
                memcpy(dst, bounce + (off - a0), len);
                return true;
            }
        }
    }
    if (pread(t.fd[r], dst, len, (off_t)off) != (ssize_t)len) return false;
    g_io.read(kIoRows, len);
    return true;
}

// Queues the reads of row `row` of t into dst (its bytes, then its companion's) on ring rr, counted as group g's: a read
// each, or with rr.dio and an O_DIRECT descriptor the A-aligned blocks around it into read slot k = 2 i + r of rr.dio
// (i: the row's index in the batch), copied out when reaped. tail: the submission ring's tail, advanced; returns the reads.
unsigned row_queue(RowRing &rr, const RowTable &t, uint64_t row, uint8_t *dst, uint32_t g, size_t i, uint64_t A, unsigned &tail) {
    Uring &u = *rr.ur;
    unsigned q = 0;
    for (int r = 0; r < 2 && t.bytes[r]; r++) {
        io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
        memset(e, 0, sizeof *e);
        e->opcode = IORING_OP_READ;
        e->fd = t.fd[r];
        e->off = t.at(r, row);
        e->addr = (uint64_t)(dst + (r ? t.bytes[0] : 0));
        e->len = t.bytes[r];
        e->user_data = (uint64_t)e->len << 32 | g;
        if (rr.dio && t.dfd[r] >= 0) {
            const size_t k = 2 * i + r;
            const uint64_t a0 = e->off / A * A, a1 = (e->off + e->len + A - 1) / A * A;
            uint8_t *src = rr.dio + k * 2 * A;
            rr.cp[k] = {(uint8_t *)e->addr, src + (e->off - a0), e->len, (uint32_t)(e->off + e->len - a0), e->fd, e->off};
            e->fd = t.dfd[r], e->off = a0, e->addr = (uint64_t)src, e->len = (uint32_t)(a1 - a0);
            e->user_data = 1ull << 63 | (uint64_t)k << 32 | g;
        }
        u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
        tail++, rr.left[g]++, rr.inflight++, q++;
    }
    return q;
}

// Publishes the queued reads up to tail and submits `count` of them.
void row_submit(RowRing &rr, unsigned tail, unsigned count) {
    Uring &u = *rr.ur;
    __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
    for (unsigned left = count; left;) {
        const int k = (int)syscall(__NR_io_uring_enter, u.fd, left, 0, 0, nullptr, 0);
        if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) throw std::runtime_error("io_uring_enter failed");
        if (k > 0) left -= (unsigned)k;
    }
}

// Takes the ring's completions until group g's reads (g < 0: all) are in; rr.bad: one of the batch failed.
void row_land(RowRing &rr, int g) {
    Uring &u = *rr.ur;
    for (;;) {
        unsigned head = *u.cq_head;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];  // user_data: length << 32 | group
            if (c.res > 0) g_io.read(kIoRows, (uint64_t)c.res);
            if (c.user_data >> 63) {  // an O_DIRECT read: 1 << 63 | read slot << 32 | group
                const RowCopy &x = rr.cp[(c.user_data >> 32) & 0x7fffffff];
                if (c.res >= (int)x.need) memcpy(x.dst, x.src, x.len);
                else if (pread(x.fd, x.dst, x.len, (off_t)x.off) != (ssize_t)x.len) rr.bad = true;  // again, buffered
                else g_io.read(kIoRows, x.len);
            } else if (c.res != (int)(c.user_data >> 32)) rr.bad = true;
            rr.left[(uint32_t)c.user_data]--, rr.inflight--, head++;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (g < 0 ? !rr.inflight : !rr.left[g]) break;
        if (syscall(__NR_io_uring_enter, u.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
    }
}

// Group g's rows (g < 0: every row) of the batch, about to be used. When a read of the batch failed: the call fails, with none of its
// reads left in flight, and the next batch starts clean.
void row_reap(RowRing &rr, int g) {
    row_land(rr, g);
    if (!rr.bad) return;
    row_land(rr, -1);
    rr.bad = false;
    throw std::runtime_error("engram row read failed");
}

// Before the stage is written again from its start: an earlier batch's reads still in flight (its forward failed, or did not want them)
// land first, and are forgotten, failed or not. Not where a row already staged is kept: a failed one would pass for read.
void row_drop(RowRing &rr) {
    row_land(rr, -1);
    rr.bad = false;
}

// Starts reading batch b (core/row_table.h) in the background, groups first to last, positions in order; the future throws
// once its threads are done if a read failed.
std::future<void> row_batch_read(const RowBatch &b, std::atomic<uint8_t> *done) {
    return std::async(std::launch::async, [b, done] {
        std::atomic<int> next{0};
        std::atomic<bool> ok{true};
        const int items = (int)b.tab.size() * b.n;
        auto work = [&] {
            // direct: a row (part 0) or its companion (part 1) is read as the align-aligned blocks around it (no page cache:
            // a pass's reads land on pages of their own, which filled the headroom and pushed this process into swap); a
            // failed direct read is read again through the page cache
            uint8_t *bounce = b.direct ? (uint8_t *)aligned_alloc(4096, 8192) : nullptr;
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
                for (int r = 0; r < b.rows; r++) {
                    uint8_t *dst = b.stage + (((size_t)g * b.ncap + j) * b.rows + r) * stride;
                    if (!row_part_read(tb, 0, (uint64_t)rows[r], dst, bounce, b.align) ||
                        (tb.bytes[1] && !row_part_read(tb, 1, (uint64_t)rows[r], dst + tb.bytes[0], bounce, b.align)))
                        good = false;
                }
                if (!good) ok = false;
                done[t].store(good ? 1 : 2);
            }
            free(bounce);
        };
        run_pool(b.threads, work);
        if (!ok) throw std::runtime_error("row read failed");
    });
}

// The token embedding table emb ([vocab][dim] BF16, the core's embedding kernel reads it) at load: read by row from the drive
// into the rows of a forward (embed_rows), or (STBL_EMBED_RESIDENT set and not 0) the whole table on the GPU.
void embed_open(stbl_model *m, const StTensor &emb) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    if (emb.type != DT_BF16 || emb.dims[0] != (uint64_t)c.dim) throw std::runtime_error("unexpected token embedding");
    const char *er = getenv("STBL_EMBED_RESIDENT");  // set and not 0: the whole table on the GPU
    if (er && er[0] && strcmp(er, "0")) {
        m->embed = upload(f, emb);
    } else {
        m->emb.fd[0] = f.fd[emb.shard], m->emb.shard[0] = emb.shard, m->emb.off[0] = emb.offset, m->emb.bytes[0] = c.dim * 2;
        CK(cudaMalloc(&m->embed, (size_t)kMaxPos * c.dim * 2));
        CK(cudaMallocHost(&m->emb_stage, (size_t)kMaxPos * c.dim * 2));
    }
}

// With the embedding table on SSD, reads the rows of tokens[0..n) into embed[0..n), so that token j is row j there
// (the same kernel then reads the same bytes).
void embed_rows(stbl_model *m, const int *tokens, int n) {
    if (m->emb.fd[0] < 0) return;
    const size_t row = (size_t)m->c.dim * 2;
    for (int j = 0; j < n; j++)
        if (!row_read(m->emb, (uint64_t)tokens[j], m->emb_stage + j * row)) throw std::runtime_error("embedding row read failed");
    // the stage is rewritten only by the next forward or draft, after this one's final sync
    CK(cudaMemcpyAsync(m->embed, m->emb_stage, n * row, cudaMemcpyHostToDevice, m->st));
}
