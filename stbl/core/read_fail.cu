// The calls that read experts through the cache (a forward, a draft, a prefill, a state save's flush). Not a compile unit:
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

template <class F>
auto reads_call(stbl_model *m, F run) {
    TestReadFail t(m);
    return run();
}
