// The calls that read experts through the cache (a forward, a draft, a prefill, a state save's flush, the block test). Not a compile unit:
// stbl/model.cu includes it last in its second anonymous namespace, so that the code before keeps its place.

// STBL_TEST_READ_FAIL=K[:N] (a test of the error path, default off): the expert reads queued by the K-th such call since the load (and by
// the N - 1 after it) fail as ones the drive refused: their pieces carry no descriptor, so the kernel returns an error for each. Looked at
// once a call, not in the read path.
struct TestReadFail {
    stbl_model *m;
    std::vector<int> fd;
    explicit TestReadFail(stbl_model *m_) : m(m_) {
        if (m->test_read_fail > 0 && --m->test_read_fail < m->test_read_fail_n) fd.assign(m->rfd.size(), -1), fd.swap(m->rfd);
    }
    ~TestReadFail() {
        if (!fd.empty()) fd.swap(m->rfd);
    }
};

// Whether no read into a cache slot is queued or in flight: a moment of it is enough for a slot no new read is queued into. The host thread
// is the only one that queues reads here, so each class, once seen empty, holds none of the earlier reads; no two locks are held together.
// The reader thread raises pf_busy and bg_busy under pf_mu, so none of its pieces is missed here; it lowers them without the lock, once
// the piece is in its slot, so a value read here can only be too high (one more look), and an aligned int is read whole.
bool reads_idle(stbl_model *m) {
    if (m->pf_defer) return false;  // STBL_PF_DEFER (experimental): its staged pieces are in no count, such slots stay out till the close
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (m->pf_reading) return false;
        if (m->ur && (__atomic_load_n(&m->ur->pf_busy, __ATOMIC_ACQUIRE) || __atomic_load_n(&m->ur->bg_busy, __ATOMIC_ACQUIRE))) return false;
    }
    if (!m->ur) return true;  // (read_pieces has joined its threads)
    std::lock_guard<std::mutex> lk(m->ur->mu);
    return m->ur->demand.empty() && !m->ur->demand_busy;
}

// stbl_model::late_slots to the free list once no read can write into them; false: not yet.
bool late_back(stbl_model *m) {
    if (m->late_slots.empty()) return true;
    if (!reads_idle(m)) return false;
    m->free_slots.insert(m->free_slots.end(), m->late_slots.begin(), m->late_slots.end());
    m->late_slots.clear();
    return true;
}

// How long a failed call waits for the prefetches in flight. Its own reads have ended before it gets here, however long the drive took
// (UrWait's destructor, core/io_uring.cu). A drive that works lands the prefetches (at most 64 pieces of 2 MiB) in well under a second; one
// that does not gives a command back after 30 s at the earliest (Linux's nvme timeout), which is not waited for here: the slots come back at
// a later call (late_back).
constexpr std::chrono::milliseconds kLateWait{1000};

// A call failed with experts of its layer in the cache's map whose bytes never came (a miss is mapped before it is read), and maybe with
// prefetches its layer had taken over still being read. Every expert the layer touched leaves the cache, and so does every prefetch not
// landed; the slots are free once no read is in flight, at the latest at a later reset, prefill or lease (late_back).
// First what the call had pointed elsewhere is put back (stbl_model::put_back): a guess that throws leaves the forward on its stream and
// buffers, and every later call would run there.
// Then both streams run dry: a forward that throws skips moe()'s wait for the stall-time guess (sp_t1), which shares buffers with the
// main stream and puts the next layer's cache rows back as they were, over what the next sequence writes there. A stream's error is
// not looked at: the call has failed already.
void reads_failed(stbl_model *m) {
    for (const auto &f : m->put_back) f();
    if (m->sp_st) cudaStreamSynchronize(m->sp_st);
    cudaStreamSynchronize(m->st);
    const auto until = std::chrono::steady_clock::now() + kLateWait;
    for (int s = 0; s < m->nur_n; s++)  // STBL_NURSERY: before pf_settle moves them into the cache; these slots stay out of use
        if (m->nur[s].tick == m->nur_tick && s != m->nur_copying) nur_unmap(m, s);
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        m->pf_queue.clear(), m->pf_bg.clear();  // no piece not started is read any more
        for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
            PfJob &jb = *it->second;
            int state = 0;
            const bool queued = jb.state.compare_exchange_strong(state, 3);
            if (!queued && state != 1) {
                ++it;
                continue;
            }
            if (!queued && !jb.nur) m->late_slots.push_back(jb.slot);
            job_unmap(m, it->first, jb, queued);
            m->pf[3]++;
            it = m->pf_jobs.erase(it);
        }
    }
    pf_settle(m);
    ExpertCache &ec = m->ec;
    for (auto it = ec.where.begin(); it != ec.where.end();) {
        const int s = it->second.first;
        if (m->ds_use[s] != m->ds_tick) {
            ++it;
            continue;
        }
        m->late_slots.push_back(s);
        if (m->evs) evs_drop(m, it->first);
        ec.lru.erase(it->second.second);
        it = ec.where.erase(it);
    }
    while (!late_back(m) && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::microseconds(100));
}

template <class F>
auto reads_call(stbl_model *m, F run) {
    TestReadFail t(m);
    try {
        return run();
    } catch (...) {
        reads_failed(m);
        throw;
    }
}
