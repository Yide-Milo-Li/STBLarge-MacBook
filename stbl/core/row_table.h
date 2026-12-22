// Row tables (S5 of the generic-engine migration; design 3.6): tables on the drive that a forward reads a few rows of (the
// token embedding when it is not resident; DeepSeek-V4.1's Engram, Hy4-flash's Engram). The recipe describes a table and
// says which rows a batch needs (DeepSeek: token ids, the Engram hash); the core reads them (core/row_table.cu): plain
// reads, O_DIRECT through a bounce buffer, or a batch on an io_uring ring submitted at the forward's start and reaped where
// the rows are used. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after core/io_uring.h.

// A table of fixed-size rows, each with an optional companion row in a table of its own (DeepSeek's Engram: 256 bytes of
// E4M3 values and their 8 bytes of E8M0 scales). A row is staged as its bytes followed by its companion's.
struct RowTable {
    int fd[2] = {-1, -1};     // buffered descriptors of the rows' and the companions' shards
    int dfd[2] = {-1, -1};    // their O_DIRECT descriptors (-1: none)
    int shard[2] = {-1, -1};  // the shards
    uint64_t off[2] = {};     // data offsets in the shards
    uint32_t bytes[2] = {};   // bytes per row; bytes[1] 0: no companion
    uint64_t at(int r, uint64_t row) const { return off[r] + row * bytes[r]; }
};

// A batch of rows read on a pool of threads (row_batch_read; the layer-wise prefill's Engram rows): item t = g * n + j, group
// g's table at the batch's position j, is the `rows` rows rows_of(ctx, g, first + j) gives, staged (each its bytes, then its
// companion's) at stage + ((g * ncap + j) * rows + r) * stride, stride = its table's bytes[0] + bytes[1]; done[t] turns 1 once
// they are in (2: a read failed).
struct RowBatch {
    std::vector<const RowTable *> tab;  // per group
    int n = 0, rows = 0;
    size_t ncap = 0;
    uint8_t *stage = nullptr;
    int64_t first = 0;
    std::vector<int64_t> (*rows_of)(const void *ctx, int g, int64_t p) = nullptr;
    const void *ctx = nullptr;
    bool direct = false;  // O_DIRECT through a bounce buffer where the table has the descriptors (row_part_read)
    uint64_t align = 512;
    int threads = 64;
    const uint8_t *skip = nullptr;  // optional [n] mask: non-zero positions skip SSD row reads (vision tokens)
};

// work() on n threads until every one returns; under a limit on threads on those that start, or on this one when none does. work takes its
// items from a shared counter, so any number of threads does all of them.
template <class F>
void run_pool(int n, F &work) {
    std::vector<std::thread> pool;
    try {
        for (int t = 0; t < n; t++) pool.emplace_back(work);
    } catch (const std::system_error &) {
        if (pool.empty()) work();
    }
    for (auto &t : pool) t.join();
}

// A ring read of whole O_DIRECT blocks, and where its bytes go once it has completed.
struct RowCopy {
    uint8_t *dst;
    const uint8_t *src;
    uint32_t len, need;  // need: the bytes the read must return to cover them
    int fd;              // the buffered descriptor, for reading them again
    uint64_t off;
};

// An io_uring ring for row reads (only the ring fields of Uring are used); reads are counted per group (DeepSeek: per
// Engram layer), so a layer waits only for its own rows.
struct RowRing {
    std::unique_ptr<Uring> ur;
    std::vector<int> left;  // per group: reads not yet reaped
    unsigned inflight = 0;
    bool bad = false;
    uint8_t *dio = nullptr;    // O_DIRECT reads: 2 * dio_align bytes per read, nullptr: plain reads (aligned_alloc: freed with the ring)
    std::vector<RowCopy> cp;   // per read slot (dio)
    ~RowRing() { free(dio); }
};
