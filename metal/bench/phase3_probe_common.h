#pragma once

// Shared utilities for Phase 3.1 measurement probe (timing, quantiles, VM stats,
// F_NOCACHE pread, environment capture, and JSON formatting).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <mach/mach.h>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <vector>

#include "host_env.h"
#include "metal/compute/dispatcher.h"
#include "metal/weights/store.h"
#include "models/qwen4_moe/metal/f11_policy.h"

namespace stbl::metal::phase3 {

using Clock = std::chrono::steady_clock;

inline double sec_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x9e3779b97f4a7c15ULL) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Interpolates at q * (n - 1), matching selection_eval.h and phase0_bench.mm.
inline double compute_quantile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

struct Stats {
    size_t n = 0;
    double min_v = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max_v = 0.0;
    double mean = 0.0;
};

inline Stats compute_stats(std::vector<double> vals) {
    Stats s;
    if (vals.empty()) return s;
    std::sort(vals.begin(), vals.end());
    s.n = vals.size();
    s.min_v = vals.front();
    s.max_v = vals.back();
    s.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(s.n);
    auto pct = [&](double q) {
        const double idx = q * static_cast<double>(s.n - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(s.n - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return vals[lo] * (1.0 - frac) + vals[hi] * frac;
    };
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    return s;
}

inline bool pread_full(int fd, void *buf, size_t len, off_t off) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (n > 0) {
            done += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

struct VmStatsSnapshot {
    uint64_t page_size = 16384;
    uint64_t free_pages = 0;
    uint64_t active_pages = 0;
    uint64_t inactive_pages = 0;
    uint64_t wired_pages = 0;
    uint64_t speculative_pages = 0;
    uint64_t external_pages = 0;
    uint64_t pageins = 0;
    uint64_t pageouts = 0;
    uint64_t compressions = 0;
    uint64_t decompressions = 0;
    uint64_t swapins = 0;
    uint64_t swapouts = 0;
    uint64_t phys_footprint_bytes = 0;
    uint64_t peak_rss_bytes = 0;
    int pressure_level = 0;
    uint64_t metal_allocated_bytes = 0;
    uint64_t metal_recommended_bytes = 0;
};

inline VmStatsSnapshot sample_vm_stats(id<MTLDevice> device = nil) {
    VmStatsSnapshot s;
    vm_size_t ps = 0;
    host_page_size(mach_host_self(), &ps);
    s.page_size = ps ? static_cast<uint64_t>(ps) : 16384ull;

    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        s.free_pages = vm.free_count;
        s.active_pages = vm.active_count;
        s.inactive_pages = vm.inactive_count;
        s.wired_pages = vm.wire_count;
        s.speculative_pages = vm.speculative_count;
        s.external_pages = vm.external_page_count;
        s.pageins = vm.pageins;
        s.pageouts = vm.pageouts;
        s.compressions = vm.compressions;
        s.decompressions = vm.decompressions;
        s.swapins = vm.swapins;
        s.swapouts = vm.swapouts;
    }
    mach_port_deallocate(mach_task_self(), host);

    task_vm_info_data_t tvm{};
    mach_msg_type_number_t tcount = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&tvm), &tcount) == KERN_SUCCESS) {
        s.phys_footprint_bytes = tvm.phys_footprint;
    }

    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        s.peak_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss);
    }

    size_t psz = sizeof(s.pressure_level);
    sysctlbyname("kern.memorystatus_vm_pressure_level", &s.pressure_level, &psz, nullptr, 0);

    if (device != nil) {
        s.metal_allocated_bytes = static_cast<uint64_t>(device.currentAllocatedSize);
        s.metal_recommended_bytes = static_cast<uint64_t>(device.recommendedMaxWorkingSetSize);
    }
    return s;
}

inline std::string query_power_source_now() {
    FILE *p = popen("/usr/bin/pmset -g batt 2>/dev/null", "r");
    if (!p) return "";
    char line[256] = {};
    std::string out;
    if (fgets(line, sizeof line, p)) {
        if (strstr(line, "AC Power") != nullptr) out = "ac_power";
        else if (strstr(line, "Battery Power") != nullptr) out = "battery_power";
    }
    while (fgets(line, sizeof line, p)) {}
    pclose(p);
    return out;
}

struct TopProc {
    int pid = 0;
    double cpu_pct = 0.0;
    double mem_pct = 0.0;
    std::string comm;
};

// Capture top CPU processes by basename only (no paths, no user names).
inline std::vector<TopProc> sample_active_processes(int limit = 8) {
    std::vector<TopProc> out;
    FILE *p = popen("/bin/ps -axo pid=,pcpu=,pmem=,ucomm= -r 2>/dev/null", "r");
    if (!p) return out;
    char line[512] = {};
    while (fgets(line, sizeof line, p) && static_cast<int>(out.size()) < limit) {
        int pid = 0;
        double cpu = 0.0, mem = 0.0;
        char comm[256] = {};
        if (sscanf(line, " %d %lf %lf %255[^\n]", &pid, &cpu, &mem, comm) == 4) {
            std::string c = comm;
            while (!c.empty() && (c.back() == ' ' || c.back() == '\t' || c.back() == '\r')) c.pop_back();
            out.push_back({pid, cpu, mem, c});
        }
    }
    pclose(p);
    return out;
}

inline std::string json_escape(const std::string &s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    out += "\"";
    return out;
}

inline std::string json_num(double v, int prec = 4) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

inline std::string stats_json(const Stats &s, int prec = 4) {
    std::ostringstream os;
    os << "{\"n\":" << s.n
       << ",\"min\":" << json_num(s.min_v, prec)
       << ",\"mean\":" << json_num(s.mean, prec)
       << ",\"p50\":" << json_num(s.p50, prec)
       << ",\"p95\":" << json_num(s.p95, prec)
       << ",\"p99\":" << json_num(s.p99, prec)
       << ",\"max\":" << json_num(s.max_v, prec)
       << "}";
    return os.str();
}

inline std::string vm_stats_json(const VmStatsSnapshot &s) {
    std::ostringstream os;
    os << "{\"page_size_bytes\":" << s.page_size
       << ",\"free_pages\":" << s.free_pages
       << ",\"active_pages\":" << s.active_pages
       << ",\"inactive_pages\":" << s.inactive_pages
       << ",\"wired_pages\":" << s.wired_pages
       << ",\"speculative_pages\":" << s.speculative_pages
       << ",\"external_pages\":" << s.external_pages
       << ",\"external_bytes\":" << (s.external_pages * s.page_size)
       << ",\"pageins\":" << s.pageins
       << ",\"pageouts\":" << s.pageouts
       << ",\"compressions\":" << s.compressions
       << ",\"decompressions\":" << s.decompressions
       << ",\"swapins\":" << s.swapins
       << ",\"swapouts\":" << s.swapouts
       << ",\"phys_footprint_bytes\":" << s.phys_footprint_bytes
       << ",\"peak_rss_bytes\":" << s.peak_rss_bytes
       << ",\"pressure_level\":" << s.pressure_level
       << ",\"metal_allocated_bytes\":" << s.metal_allocated_bytes
       << ",\"metal_recommended_bytes\":" << s.metal_recommended_bytes
       << "}";
    return os.str();
}

// Opens dedicated O_RDONLY file descriptors for all main Lxx.f11 files with F_NOCACHE=1 and F_RDAHEAD=0.
struct LayerFds {
    std::vector<int> fds;

    bool open_from_store(const stbl::metal::weights::WeightStore &store, std::string &err_out) {
        close_all();
        const auto &es = store.catalog().expert_store;
        // Find main layers 0..39 in order.
        fds.assign(40, -1);
        for (const auto &ly : es.layers) {
            if (ly.group != stbl::metal::weights::ExpertGroup::kMain) continue;
            if (ly.group_layer >= 40) continue;
            int fd = ::open(ly.canonical_path.c_str(), O_RDONLY);
            if (fd < 0) {
                err_out = "open failed for layer " + std::to_string(ly.group_layer) + ": " + strerror(errno);
                close_all();
                return false;
            }
            if (fcntl(fd, F_NOCACHE, 1) != 0) {
                err_out = "fcntl(F_NOCACHE, 1) failed for layer " + std::to_string(ly.group_layer);
                ::close(fd);
                close_all();
                return false;
            }
            if (fcntl(fd, F_RDAHEAD, 0) != 0) {
                err_out = "fcntl(F_RDAHEAD, 0) failed for layer " + std::to_string(ly.group_layer);
                ::close(fd);
                close_all();
                return false;
            }
            fds[ly.group_layer] = fd;
        }
        for (size_t i = 0; i < 40; ++i) {
            if (fds[i] < 0) {
                err_out = "missing main layer " + std::to_string(i) + " in store";
                close_all();
                return false;
            }
        }
        return true;
    }

    void close_all() {
        for (int &fd : fds) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
        fds.clear();
    }

    ~LayerFds() { close_all(); }
};

struct ProbeEnvRecord {
    stbl::metal::compute::selection::HostEnvironment host;
    std::string power_source_end;
    std::string started_utc;
    std::string finished_utc;
    std::vector<TopProc> top_procs_start;
    std::vector<TopProc> top_procs_end;
    uint64_t ram_bytes = 0;
    uint64_t page_size_bytes = 0;
    uint32_t logical_cpus = 0;
    uint32_t super_cores = 0;
    uint32_t perf_cores = 0;
    std::string cpu_brand;

    void capture_start() {
        started_utc = stbl::metal::compute::report::utc_now_iso();
        host = stbl::metal::compute::selection::capture_host_environment_start();
        top_procs_start = sample_active_processes(8);
        size_t sz = sizeof(ram_bytes);
        sysctlbyname("hw.memsize", &ram_bytes, &sz, nullptr, 0);
        vm_size_t ps = 0;
        host_page_size(mach_host_self(), &ps);
        page_size_bytes = ps;
        sz = sizeof(logical_cpus);
        sysctlbyname("hw.ncpu", &logical_cpus, &sz, nullptr, 0);
        sz = sizeof(super_cores);
        sysctlbyname("hw.perflevel0.physicalcpu", &super_cores, &sz, nullptr, 0);
        sz = sizeof(perf_cores);
        sysctlbyname("hw.perflevel1.physicalcpu", &perf_cores, &sz, nullptr, 0);
        size_t bsz = 0;
        if (sysctlbyname("machdep.cpu.brand_string", nullptr, &bsz, nullptr, 0) == 0 && bsz > 0) {
            cpu_brand.assign(bsz, '\0');
            sysctlbyname("machdep.cpu.brand_string", cpu_brand.data(), &bsz, nullptr, 0);
            while (!cpu_brand.empty() && cpu_brand.back() == '\0') cpu_brand.pop_back();
        }
    }

    void capture_end() {
        stbl::metal::compute::selection::capture_host_environment_end(host);
        power_source_end = query_power_source_now();
        top_procs_end = sample_active_processes(8);
        finished_utc = stbl::metal::compute::report::utc_now_iso();
    }

    std::string json() const {
        auto procs_json = [](const std::vector<TopProc> &v) {
            std::ostringstream os;
            os << "[";
            for (size_t i = 0; i < v.size(); ++i) {
                os << (i ? "," : "") << "{\"pid\":" << v[i].pid
                   << ",\"cpu_pct\":" << json_num(v[i].cpu_pct, 1)
                   << ",\"mem_pct\":" << json_num(v[i].mem_pct, 1)
                   << ",\"comm\":" << json_escape(v[i].comm) << "}";
            }
            os << "]";
            return os.str();
        };
        std::ostringstream os;
        os << "{"
           << "\"started_utc\":" << json_escape(started_utc)
           << ",\"finished_utc\":" << json_escape(finished_utc)
           << ",\"cpu_brand\":" << json_escape(cpu_brand)
           << ",\"logical_cpus\":" << logical_cpus
           << ",\"perf_level0_cores\":" << super_cores
           << ",\"perf_level1_cores\":" << perf_cores
           << ",\"ram_bytes\":" << ram_bytes
           << ",\"page_size_bytes\":" << page_size_bytes
           << ",\"power_source_start\":" << (host.power_source.empty() ? "null" : json_escape(host.power_source))
           << ",\"power_source_end\":" << (power_source_end.empty() ? "null" : json_escape(power_source_end))
           << ",\"host\":" << stbl::metal::compute::selection::host_environment_json(host)
           << ",\"top_processes_start\":" << procs_json(top_procs_start)
           << ",\"top_processes_end\":" << procs_json(top_procs_end)
           << "}";
        return os.str();
    }
};

inline bool verify_gd_policy(const stbl::metal::compute::Dispatcher &disp, std::string &err_out) {
    using namespace stbl::metal::compute;
    using namespace stbl::models::qwen4_moe::metal;
    const F11Policy policy = F11Policy::selected(disp);
    MoeSublayerRequest req;
    req.shape = kQwen4MoeSublayerShape;
    policy.bind(req);
    if (req.gate_up_variant.decode != F11DecodeKind::kDec4Words || req.gate_up_variant.stage_words != 0 ||
        req.down_variant.decode != F11DecodeKind::kDec4Bytes || req.down_variant.stage_words != 0) {
        err_out = "F11Policy::selected fell back to scalar (" +
                  f11_gemv_variant_name(req.gate_up_variant) + " / " +
                  f11_gemv_variant_name(req.down_variant) + "); refusing to time";
        return false;
    }
    return true;
}

}  // namespace stbl::metal::phase3
