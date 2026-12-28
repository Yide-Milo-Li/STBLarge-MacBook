// split_engine.py: stbl/model.cu lines 3331-3469, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- Engram ----------------------------------------------------------------------------------------

// Sentinel stored in DsState::history for vision token positions (matches official inference/engram.py DEAD):
// no n-gram may include or cross a vision position; lookback truncates to eng_pad at the first kEngDead.
constexpr int64_t kEngDead = -1;

// Table rows of engram layer li for history position p.
std::vector<int64_t> engram_rows(const stbl_model *m, int li, int p) {
    const int per_layer = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    std::vector<int64_t> rows(per_layer);
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < ds_of(m)->eng_ngram; shift++) {
        int64_t tok = ds_of(m)->eng_pad;
        if (!blocked && p >= shift) {
            const int64_t v = ds_of(m)->history[p - shift];
            if (v == kEngDead) blocked = true;
            else tok = v;
        }
        const uint64_t prod = (uint64_t)tok * ds_of(m)->mult[(size_t)li * ds_of(m)->eng_ngram + shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < ds_of(m)->eng_heads; h++) {
            const int j = (shift - 1) * ds_of(m)->eng_heads + h;
            const uint64_t pr = ds_of(m)->primes[(size_t)li * per_layer + j];
            uint64_t off = 0;
            for (int q = 0; q < j; q++) off += ds_of(m)->primes[(size_t)li * per_layer + q];
            rows[j] = (int64_t)(rolling % pr + off);
        }
    }
    return rows;
}

// Reads the rows of every engram layer for the last n history positions into eng_stage
// [position][engram layer][64 rows][264 bytes], first engram layer first: in one io_uring batch submitted here
// (STBL_ENGRAM_URING, core/row_table.cu, reaped by engram()), else with 32 threads; the rows depend only on the tokens, so
// the reads run while the GPU works through the layers before them.
void read_engram(stbl_model *m, int n) {
    struct Row {
        uint8_t *dst;
        const Layer *l;
        uint64_t row;
        int li;
    };
    std::vector<Row> todo;
    const int nl = (int)ds_of(m)->eng_layers.size();
    for (int li = 0; li < nl; li++) {
        const Layer *l = &m->L[ds_of(m)->eng_layers[li]];
        for (int j = 0; j < n; j++) {
            const std::vector<int64_t> rows = engram_rows(m, li, (int)ds_of(m)->history.size() - n + j);
            for (size_t r = 0; r < rows.size(); r++)
                todo.push_back({ds_of(m)->eng_stage + (((size_t)j * nl + li) * 64 + r) * 264, l, (uint64_t)rows[r], li});
        }
    }
    if (ds_of(m)->eng_ring.ur) {
        RowRing &rr = ds_of(m)->eng_ring;
        row_drop(rr);  // the last forward's reads (its engram layers have reaped them unless it failed)
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t i = 0; i < todo.size(); i++)  // its 256 E4M3 bytes, its 8 E8M0 scales
            queued += row_queue(rr, ds_of(todo[i].l)->eng_rows, todo[i].row, todo[i].dst, (uint32_t)todo[i].li, i, m->dio_align, tail);
        row_submit(rr, tail, queued);
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t r; ok && (r = next++) < todo.size();) {  // a row: its 256 E4M3 bytes, then its 8 E8M0 scales
            const Row &w = todo[r];
            if (!row_read(ds_of(w.l)->eng_rows, w.row, w.dst)) ok = false;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < 32; t++) pool.emplace_back(work);  // two small reads per row (32 threads: 5.7 -> 2.2 ms/token waited)
    for (auto &t : pool) t.join();
    if (!ok) throw std::runtime_error("engram row read failed");
}

void engram(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int li = ds_of(l)->engram, nl = (int)ds_of(m)->eng_layers.size();
    mark(m, T_ENGRAM);
    const int per_layer = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    if (ds_of(m)->eng_read.valid()) ds_of(m)->eng_read.get();  // rethrows a failed read
    else if (ds_of(m)->eng_ring.ur) row_reap(ds_of(m)->eng_ring, li);
    for (int j = 0; j < n; j++) {
        uint8_t *raw = ds_of(m)->eng_raw + (size_t)j * 64 * 264;
        CK(cudaMemcpyAsync(raw, ds_of(m)->eng_stage + ((size_t)j * nl + li) * 64 * 264, (size_t)per_layer * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(ds_of(m)->eng_vals + (size_t)j * per_layer * 256, raw, per_layer, m->st);
    }
    gemv_n(m, ds_of(l)->eng_kv, ds_of(m)->eng_kv, ds_of(m)->eng_vals, n, true);
    for (int j = 0; j < n; j++)
        stbl_engram_gate(m->h + (size_t)j * c.hc * c.dim, ds_of(m)->eng_kv + (size_t)j * (c.hc + 1) * c.dim, ds_of(l)->eng_q, ds_of(l)->eng_k,
                         c.dim, c.hc, c.eps, m->st);
    // eng_stage is rewritten only by the next forward's read_engram, after this forward's final sync
    mark(m, T_HC);
}
