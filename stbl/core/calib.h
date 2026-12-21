// Derived switches and load-time measurements (S9 of the generic-engine migration; design 4.2, 4.3): core/knobs.cu derives
// the defaults of the switches that depend on the model's shape and the drive's speed; core/calib.cu measures the machine
// once and keeps the result in <state dir>/calib.json. Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace, before core/engine.h.

// The machine's numbers (core/calib.cu): the drive's read speed for expert pieces D, a read's start-up latency t0, the GPU's
// read bandwidth B (device memory; host NUMA memory, 0: not measured), a sleeping thread's wake-up latency.
// The reference Spark's D by this self-test (isolated 2 MiB random reads); its sequential runs read about 11.6 GB/s and the
// engine's expert reads with their scales about 11.3. The derived switches (core/knobs.cu) and STBL_SPEC_WAIT's read
// estimate were tuned on it.
constexpr double kRefDiskGbps = 10.72;
// The measuring method's version, kept in each calib.json entry ("calib_version"; an entry without it: 1). An entry of another
// version is not used: the next load measures again and writes this one. Raised whenever a change to core/calib.cu makes
// its numbers differ from what the earlier method measured.
constexpr int kCalibVersion = 1;

struct Calib {
    double disk_gbps = kRefDiskGbps, t0_ms = 0.35, b_dev_gbps = 240, b_host_gbps = 0, wake_us = 145;  // the reference: this Spark
    std::string from = "reference";  // "calib.json", "measured", "reference" (STBL_CALIB=0 or nothing to measure with)
    bool forced = false;             // STBL_DISK_GBPS set: disk_gbps is that
    bool provisional = false;        // measured while the drive was busy or unsteady: kept for this load, measured again at the next
    int row_threads = 0;             // threads for a pass's 4 KiB row reads (calib_row_threads); 0: not measured. After the flags: no offset moves
    // STBL_SPEC_WAIT's read estimate in bytes per millisecond: D on the 12.3e6 it was tuned with at the reference drive
    // (the reference: 12.3e6 exactly)
    double disk_bpms() const { return disk_gbps / kRefDiskGbps * 12.3e6; }
};

// The shape the switches are derived from: the MoE layers, experts and top k per layer, an expert's bytes (its cache slot),
// the drive's speed in bytes per second.
struct KnobIn {
    int layers = 0, experts = 0, topk = 0;
    double expert_bytes = 0, disk_bps = 0;
};

// The derived defaults (design 4.2); DeepSeek-V4.1-Flash at the reference D gives the values the engine had (6, 12, 12, 5,
// 32, 1024, 4096; a host-only unit test checks).
struct Knobs {
    int spec_topk = 0;        // STBL_SPEC_TOPK = topk
    int heat_soft_k = 0;      // STBL_HEAT_SOFT's K = 2 topk
    int pf_verify = 0;        // STBL_PREFETCH_VERIFY = 2 topk
    int prefetch = 0;         // STBL_PREFETCH = round(8.77 ms x D / E)
    int spec_cap = 0;         // STBL_SPEC_CAP = round(56.1 ms x D / E)
    int evict_tail = 0;       // STBL_EVICT_TAIL = L E / 15, to a multiple of 128
    int evict_long_tail = 0;  // STBL_EVICT_LONG's tail = 4 STBL_EVICT_TAIL
};
