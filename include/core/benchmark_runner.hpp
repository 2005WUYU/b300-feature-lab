#pragma once

// Core Multi-Metric Synchronous Median Runner & Per-Probe Frequency/Power Telemetry.
// Fixes:
//  - Side-channel metrics previously overwritten by last-round raw value (Defect 4C & 6)
//  - Single start/end frequency check missing thermal throttling across sub-probes (Defect 9)
//  - Explicit S0 / S1 / S2 software-stack coupling tier tagging

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numeric>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "hal/hal_common.cuh"
#include "json_writer.hpp"
#include "nvml_monitor.hpp"

namespace gpucalib {

enum class SoftwareStackTier : int {
    kS0_SiliconInvariant = 0,   // Pure silicon invariant (latency ticks, cache capacities, wave size)
    kS1_BareIsaToolchain = 1,   // Bare PTX/ISA + compiler/firmware ceiling (sustained TFLOPS/GBs)
    kS2_VendorRuntimeLib = 2,   // Vendor runtime/driver Copy Engine or collective library
    kS3_FrameworkDispatch = 3   // High-level framework eager dispatch (excluded from HardwareProfile)
};

inline const char* tier_to_cstr(SoftwareStackTier tier) {
    switch (tier) {
        case SoftwareStackTier::kS0_SiliconInvariant:  return "S0";
        case SoftwareStackTier::kS1_BareIsaToolchain:  return "S1";
        case SoftwareStackTier::kS2_VendorRuntimeLib:  return "S2";
        case SoftwareStackTier::kS3_FrameworkDispatch: return "S3";
    }
    return "S1";
}

struct BenchmarkConfig {
    int device_id = 0;
    int warmup_rounds = 3;
    int timed_rounds = 15;
    bool quick_mode = false;
    bool verbose = true;
    bool enable_adaptive_sweep = true;
    uint64_t ibgda_uar_bar_ptr = 0;  // Optional physical RNIC BAR0 UAR GPU-mapped address

    int effective_warmup() const { return quick_mode ? 2 : warmup_rounds; }
    int effective_rounds() const { return quick_mode ? 5 : timed_rounds; }
};

struct MetricStats {
    double median = 0.0;
    double mean = 0.0;
    double std_dev = 0.0;
    double min_val = 0.0;
    double max_val = 0.0;
    double p99 = 0.0;
    double cv_pct = 0.0;  // Coefficient of variation (%)
    bool noisy = false;   // True if CV > 3.0%

    JsonValue to_json() const {
        JsonValue j = JsonValue::object();
        j["median"] = median;
        j["mean"] = mean;
        j["std_dev"] = std_dev;
        j["min"] = min_val;
        j["max"] = max_val;
        j["p99"] = p99;
        j["cv_pct"] = cv_pct;
        j["noisy"] = noisy;
        return j;
    }
};

inline MetricStats compute_stats(std::vector<double> samples) {
    MetricStats s{};
    if (samples.empty()) return s;

    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();

    s.min_val = samples.front();
    s.max_val = samples.back();
    if (n % 2 == 1) {
        s.median = samples[n / 2];
    } else {
        s.median = 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    }

    const size_t p99_idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.99 * n)) - 1);
    s.p99 = samples[p99_idx];

    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    s.mean = sum / static_cast<double>(n);

    double sq_diff = 0.0;
    for (double v : samples) {
        double d = v - s.mean;
        sq_diff += d * d;
    }
    s.std_dev = (n > 1) ? std::sqrt(sq_diff / static_cast<double>(n - 1)) : 0.0;
    s.cv_pct = (std::abs(s.mean) > 1e-12) ? (100.0 * s.std_dev / std::abs(s.mean)) : 0.0;
    s.noisy = (s.cv_pct > 3.0);
    return s;
}

// Optional sidecar. Write only after the timed samples, preserving retries
// and the source location of each measurement for independent analysis.
inline void trace_samples(const char* file, int line, unsigned long long point,
                          int attempt, size_t metric, const std::vector<double>& samples) {
    static FILE* log = []() -> FILE* {
        const char* name = std::getenv("B300_SAMPLES");
        if (!name || !*name) return nullptr;
        FILE* f = std::fopen(name, "wx");
        if (!f) throw std::runtime_error("Cannot create B300_SAMPLES (path exists or unwritable)");
        std::fprintf(f, "file,line,point,attempt,metric,samples...\n");
        return f;
    }();
    if (!log) return;
    std::fprintf(log, "%s,%d,%llu,%d,%zu", file, line, point, attempt, metric);
    for (double value : samples) std::fprintf(log, ",%.17g", value);
    std::fputc('\n',log);
}

inline unsigned long long next_point() {
    static unsigned long long n = 0;
    return ++n;
}

// Execute a single-scalar probe function with warmups and automatic retry once if noisy.
template <typename ProbeFn>
inline MetricStats run_calibrated_metric(const BenchmarkConfig& cfg, ProbeFn&& fn,
        const char* file = __builtin_FILE(), int line = __builtin_LINE()) {
    const auto point = next_point();
    int attempt = 0;
    const int warmups = cfg.effective_warmup();
    const int rounds = cfg.effective_rounds();

    for (int i = 0; i < warmups; ++i) {
        (void)fn();
    }

    auto collect = [&]() {
        std::vector<double> samples;
        samples.reserve(rounds);
        for (int i = 0; i < rounds; ++i) {
            samples.push_back(fn());
        }
        trace_samples(file, line, point, attempt++, 0, samples);
        return compute_stats(std::move(samples));
    };

    MetricStats res = collect();
    if (res.noisy && !cfg.quick_mode) {
        MetricStats retry = collect();
        if (retry.cv_pct < res.cv_pct) {
            return retry;
        }
    }
    return res;
}

// Synchronous multi-metric statistics result for K simultaneously measured outputs
// (e.g., foreground compute TFLOPS + concurrent DMA/SM copy GB/s, or IBGDA ns + cycles + PCIe RTT).
template <size_t K>
struct MultiMetricStats {
    std::array<MetricStats, K> metrics{};
    std::array<double, K> paired_at_primary_median{};

    double median(size_t idx) const { return metrics[idx].median; }
};

template <size_t K, typename MultiProbeFn>
inline MultiMetricStats<K> run_calibrated_multi_metric(
    const BenchmarkConfig& cfg, MultiProbeFn&& fn,
    const char* file = __builtin_FILE(), int line = __builtin_LINE()) {
    const auto point = next_point();
    int attempt = 0;
    static_assert(K >= 1, "MultiMetricStats requires K >= 1");
    const int warmups = cfg.effective_warmup();
    const int rounds = cfg.effective_rounds();

    for (int i = 0; i < warmups; ++i) {
        (void)fn();
    }

    auto collect = [&]() -> MultiMetricStats<K> {
        std::vector<std::array<double, K>> raw_rows;
        raw_rows.reserve(rounds);
        std::array<std::vector<double>, K> cols;
        for (size_t k = 0; k < K; ++k) cols[k].reserve(rounds);

        for (int i = 0; i < rounds; ++i) {
            std::array<double, K> row = fn();
            raw_rows.push_back(row);
            for (size_t k = 0; k < K; ++k) {
                cols[k].push_back(row[k]);
            }
        }

        MultiMetricStats<K> out{};
        for (size_t k = 0; k < K; ++k) {
            trace_samples(file, line, point, attempt, k, cols[k]);
            out.metrics[k] = compute_stats(cols[k]);
        }

        ++attempt;
        // Locate the round whose primary metric (index 0) is closest to primary median
        size_t best_idx = 0;
        double best_dist = 1e300;
        for (size_t i = 0; i < raw_rows.size(); ++i) {
            double d = std::abs(raw_rows[i][0] - out.metrics[0].median);
            if (d < best_dist) {
                best_dist = d;
                best_idx = i;
            }
        }
        if (!raw_rows.empty()) {
            out.paired_at_primary_median = raw_rows[best_idx];
        }
        return out;
    };

    MultiMetricStats<K> res = collect();
    if (res.metrics[0].noisy && !cfg.quick_mode) {
        MultiMetricStats<K> retry = collect();
        if (retry.metrics[0].cv_pct < res.metrics[0].cv_pct) {
            return retry;
        }
    }
    return res;
}

// ============================================================================
// On-Silicon Active SM Frequency Micro-Kernel & Per-Probe Telemetry Recorder
// ============================================================================

namespace detail {
template <int Tag = 0>
__global__ void probe_active_sm_frequency_kernel(
    int loops, double* out_mhz, uint32_t* sink) {
    float acc = 1.0001f + static_cast<float>(threadIdx.x) * 1e-6f;
    const float b = 1.000001f;
    const float c = 1e-5f;

    hal::cta_barrier();
    uint64_t t0 = 0, c0 = 0;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        t0 = hal::read_globaltimer();
        c0 = hal::read_clock64();
    }
    hal::cta_barrier();

    #pragma unroll 1
    for (int i = 0; i < loops; ++i) {
        CALIB_REP_256(hal::alu_fp32_fma(acc, b, c);)
    }

    hal::cta_barrier();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint64_t c1 = hal::read_clock64();
        uint64_t t1 = hal::read_globaltimer();
        double delta_ns = static_cast<double>(t1 > t0 ? (t1 - t0) : 1);
        double delta_clk = static_cast<double>(c1 > c0 ? (c1 - c0) : 0);
        out_mhz[0] = (delta_clk / delta_ns) * 1000.0;
    }
    hal::prevent_dce_f32(acc, sink);
}
}  // namespace detail

inline double measure_silicon_sm_clock_mhz(
    const DeviceContext& ctx, bool full_warmup = false, bool steady_state_200ms = false) {
    DeviceBuffer<double> d_mhz(1);
    DeviceBuffer<uint32_t> d_sink(1);
    d_mhz.zero();
    d_sink.zero();

    const int blocks = std::max(1, ctx.sm_count() * 2);
    if (full_warmup) {
        if (steady_state_200ms) {
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                detail::probe_active_sm_frequency_kernel<0><<<blocks, 256>>>(
                    4096, d_mhz.data(), d_sink.data());
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed_ms >= 200) break;
            }
        } else {
            detail::probe_active_sm_frequency_kernel<0><<<blocks, 256>>>(
                2048, d_mhz.data(), d_sink.data());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    const int sample_loops = full_warmup ? 8192 : 4096;
    detail::probe_active_sm_frequency_kernel<0><<<blocks, 256>>>(
        sample_loops, d_mhz.data(), d_sink.data());
    CUDA_CHECK(cudaDeviceSynchronize());

    double mhz = 0.0;
    CUDA_CHECK(cudaMemcpy(&mhz, d_mhz.data(), sizeof(double), cudaMemcpyDeviceToHost));
    if (mhz <= 0.0) {
        mhz = ctx.prop_sm_clock_mhz();
    }
    return mhz;
}

struct SubprobeTelemetryRecord {
    std::string subprobe_name;
    SoftwareStackTier tier = SoftwareStackTier::kS1_BareIsaToolchain;
    double pre_silicon_sm_mhz = 0.0;
    double post_silicon_sm_mhz = 0.0;
    double clock_drift_pct = 0.0;
    bool thermal_throttling_suspected = false;
    double elapsed_wall_sec = 0.0;
    NvmlSnapshot nvml_pre{};
    NvmlSnapshot nvml_post{};

    JsonValue to_json() const {
        JsonValue j = JsonValue::object();
        j["subprobe"] = subprobe_name;
        j["software_stack_tier"] = tier_to_cstr(tier);
        j["silicon_sm_clock_pre_mhz"] = pre_silicon_sm_mhz;
        j["silicon_sm_clock_post_mhz"] = post_silicon_sm_mhz;
        j["clock_drift_pct"] = clock_drift_pct;
        j["thermal_throttling_suspected"] = thermal_throttling_suspected;
        j["elapsed_wall_sec"] = elapsed_wall_sec;
        j["nvml_pre"] = nvml_pre.to_json();
        j["nvml_post"] = nvml_post.to_json();
        return j;
    }
};

class ProbeTelemetryRunner {
public:
    ProbeTelemetryRunner(const DeviceContext& ctx, const BenchmarkConfig& cfg, const NvmlMonitor& nvml)
        : ctx_(ctx), cfg_(cfg), nvml_(nvml) {
        initial_burst_mhz_ = measure_silicon_sm_clock_mhz(ctx_, true, !cfg_.quick_mode);
        initial_nvml_ = nvml_.query(cfg_.device_id);
        max_observed_sm_mhz_ = initial_burst_mhz_;
        min_observed_sm_mhz_ = initial_burst_mhz_;
    }

    double initial_burst_mhz() const { return initial_burst_mhz_; }
    const NvmlSnapshot& initial_nvml() const { return initial_nvml_; }
    double max_observed_sm_mhz() const { return max_observed_sm_mhz_; }
    double min_observed_sm_mhz() const { return min_observed_sm_mhz_; }

    double median_post_sm_mhz() const {
        if (records_.empty()) return initial_burst_mhz_;
        std::vector<double> vals;
        vals.reserve(records_.size());
        for (const auto& r : records_) vals.push_back(r.post_silicon_sm_mhz);
        return compute_stats(std::move(vals)).median;
    }

    template <typename SubsuiteFn>
    JsonValue run_subprobe(
        const std::string& subprobe_name,
        SoftwareStackTier primary_tier,
        SubsuiteFn&& fn) {
        SubprobeTelemetryRecord rec{};
        rec.subprobe_name = subprobe_name;
        rec.tier = primary_tier;
        rec.nvml_pre = nvml_.query(cfg_.device_id);
        rec.pre_silicon_sm_mhz = measure_silicon_sm_clock_mhz(ctx_, false);

        const auto wall_t0 = std::chrono::steady_clock::now();
        JsonValue payload = fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto wall_t1 = std::chrono::steady_clock::now();

        rec.post_silicon_sm_mhz = measure_silicon_sm_clock_mhz(ctx_, false);
        rec.nvml_post = nvml_.query(cfg_.device_id);
        rec.elapsed_wall_sec = std::chrono::duration<double>(wall_t1 - wall_t0).count();

        if (rec.pre_silicon_sm_mhz > 1e-6) {
            rec.clock_drift_pct =
                100.0 * std::abs(rec.post_silicon_sm_mhz - rec.pre_silicon_sm_mhz) / rec.pre_silicon_sm_mhz;
        }
        if (initial_burst_mhz_ > 1e-6) {
            const double drop_vs_burst =
                100.0 * (initial_burst_mhz_ - rec.post_silicon_sm_mhz) / initial_burst_mhz_;
            rec.thermal_throttling_suspected = (drop_vs_burst > 5.0);
        }

        max_observed_sm_mhz_ = std::max({max_observed_sm_mhz_, rec.pre_silicon_sm_mhz, rec.post_silicon_sm_mhz});
        min_observed_sm_mhz_ = std::min({min_observed_sm_mhz_, rec.pre_silicon_sm_mhz, rec.post_silicon_sm_mhz});

        if (payload.is_object()) {
            payload["software_stack_tier"] = tier_to_cstr(primary_tier);
            payload["probe_telemetry"] = rec.to_json();
        }
        records_.push_back(rec);
        return payload;
    }

    JsonValue timeline_to_json() const {
        JsonValue arr = JsonValue::array();
        for (const auto& r : records_) {
            arr.push_back(r.to_json());
        }
        return arr;
    }

    const std::vector<SubprobeTelemetryRecord>& records() const { return records_; }

private:
    const DeviceContext& ctx_;
    const BenchmarkConfig& cfg_;
    const NvmlMonitor& nvml_;
    double initial_burst_mhz_ = 0.0;
    double max_observed_sm_mhz_ = 0.0;
    double min_observed_sm_mhz_ = 0.0;
    NvmlSnapshot initial_nvml_{};
    std::vector<SubprobeTelemetryRecord> records_;
};

}  // namespace gpucalib
