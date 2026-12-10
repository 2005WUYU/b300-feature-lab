#pragma once

// Adaptive Parameter Sweeper (Coarse Logarithmic Scan + Second-Order Difference Knee Refinement).
// Implements Section 7.1.1 of 01_GPU硬件性能校准与Microbench设计规范.md:
//   1. Evaluates a coarse 2x logarithmic grid first.
//   2. Computes first-order log-log slopes and second-order finite differences |Delta^2 log(y)|
//      plus relative step jumps |y_{i+1} - y_i| / min(y_i, y_{i+1}).
//   3. Automatically bisects and densifies intervals around Cache/TLB capacity cliffs,
//      Empirical Roofline knees, Little's Law saturation bends, and Atomic contention knees.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "json_writer.hpp"

namespace gpucalib {

struct AdaptiveSweepOptions {
    bool enabled = true;
    size_t coarse_stride = 4;            // Stride in candidate table for coarse initial pass
    int max_refinement_depth = 3;        // Recursive midpoint subdivision depth
    double second_diff_threshold = 0.28; // |slope[i] - slope[i-1]| threshold in log-log space
    double rel_jump_threshold = 0.18;    // >= 18% relative jump triggers local bisection
};

template <typename ResultT>
struct AdaptiveSweepOutput {
    std::vector<ResultT> points;  // Sorted along candidate index
    size_t coarse_evaluated = 0;
    size_t refined_added = 0;
    std::vector<double> detected_inflection_x;

    JsonValue metadata_to_json() const {
        JsonValue j = JsonValue::object();
        j["coarse_points"] = static_cast<uint64_t>(coarse_evaluated);
        j["refined_points_added"] = static_cast<uint64_t>(refined_added);
        j["total_points"] = static_cast<uint64_t>(points.size());
        JsonValue knees = JsonValue::array();
        for (double kx : detected_inflection_x) {
            knees.push_back(kx);
        }
        j["detected_inflection_x"] = std::move(knees);
        return j;
    }
};

// Build a hardware-aligned fine geometric candidate table (e.g., 8 steps per octave = ~1.09x spacing)
// between [min_val, max_val], rounded to multiples of `align_quantum`.
inline std::vector<size_t> build_aligned_geometric_grid(
    size_t min_val, size_t max_val, int steps_per_octave = 8, size_t align_quantum = 128) {
    std::vector<size_t> grid;
    if (min_val > max_val || max_val == 0) return grid;

    const size_t q = std::max<size_t>(1, align_quantum);
    const double ratio = std::pow(2.0, 1.0 / static_cast<double>(std::max(1, steps_per_octave)));

    for (double v = static_cast<double>(min_val); v <= static_cast<double>(max_val) * 1.0001; v *= ratio) {
        size_t snapped = (static_cast<size_t>(std::llround(v)) / q) * q;
        if (snapped < min_val) snapped = ((min_val + q - 1) / q) * q;
        if (snapped > max_val) snapped = (max_val / q) * q;
        if (snapped > 0 && (grid.empty() || grid.back() != snapped)) {
            grid.push_back(snapped);
        }
    }
    const size_t end_snapped = (max_val / q) * q;
    if (end_snapped > 0 && (grid.empty() || grid.back() != end_snapped)) {
        grid.push_back(end_snapped);
    }
    return grid;
}

template <typename CandT, typename EvalFn, typename XFn, typename YFn>
inline auto run_adaptive_table_sweep(
    const std::vector<CandT>& candidates,
    const AdaptiveSweepOptions& opts,
    EvalFn&& eval_fn,
    XFn&& get_x,
    YFn&& get_y) -> AdaptiveSweepOutput<decltype(eval_fn(candidates[0]))> {
    using ResultT = decltype(eval_fn(candidates[0]));
    AdaptiveSweepOutput<ResultT> out{};
    if (candidates.empty()) return out;

    const size_t n = candidates.size();
    const size_t stride = std::max<size_t>(1, opts.coarse_stride);
    std::map<size_t, ResultT> evaluated;

    // 1. Coarse logarithmic pass
    for (size_t idx = 0; idx < n; idx += stride) {
        evaluated.emplace(idx, eval_fn(candidates[idx]));
    }
    if (evaluated.find(n - 1) == evaluated.end()) {
        evaluated.emplace(n - 1, eval_fn(candidates[n - 1]));
    }
    out.coarse_evaluated = evaluated.size();

    // 2. Iterative second-order finite-difference & step-jump local refinement
    std::set<double> knee_xs;
    if (opts.enabled && opts.max_refinement_depth > 0 && n >= 3) {
        for (int depth = 0; depth < opts.max_refinement_depth; ++depth) {
            std::vector<size_t> idxs;
            idxs.reserve(evaluated.size());
            for (const auto& kv : evaluated) idxs.push_back(kv.first);

            const size_t m = idxs.size();
            if (m < 2) break;

            std::vector<double> xs(m), ys(m);
            double x_shift = 0.0;
            for (size_t k = 0; k < m; ++k) {
                xs[k] = static_cast<double>(get_x(evaluated.at(idxs[k])));
                ys[k] = std::max(1e-12, std::abs(static_cast<double>(get_y(evaluated.at(idxs[k])))));
                if (xs[k] <= 0.0) x_shift = 1.0;
            }

            std::vector<double> slopes(m - 1, 0.0);
            std::vector<double> jumps(m - 1, 0.0);
            for (size_t k = 0; k + 1 < m; ++k) {
                const double lx0 = std::log(std::max(1e-12, xs[k] + x_shift));
                const double lx1 = std::log(std::max(1e-12, xs[k + 1] + x_shift));
                const double dx = std::max(1e-9, lx1 - lx0);
                const double dy = std::log(ys[k + 1]) - std::log(ys[k]);
                slopes[k] = dy / dx;
                jumps[k] = std::abs(ys[k + 1] - ys[k]) / std::min(ys[k], ys[k + 1]);
            }

            std::vector<double> sec_diff(m, 0.0);
            for (size_t k = 1; k + 1 < m; ++k) {
                sec_diff[k] = std::abs(slopes[k] - slopes[k - 1]);
            }

            std::vector<size_t> new_indices;
            for (size_t k = 0; k + 1 < m; ++k) {
                const size_t left_idx = idxs[k];
                const size_t right_idx = idxs[k + 1];
                if (right_idx - left_idx < 2) continue;

                const bool sharp_jump = (jumps[k] >= opts.rel_jump_threshold);
                const bool high_curvature =
                    (sec_diff[k] >= opts.second_diff_threshold) ||
                    (sec_diff[k + 1] >= opts.second_diff_threshold);

                if (sharp_jump || high_curvature) {
                    const size_t mid_idx = left_idx + (right_idx - left_idx) / 2;
                    if (evaluated.find(mid_idx) == evaluated.end()) {
                        new_indices.push_back(mid_idx);
                    }
                    if (sec_diff[k] >= opts.second_diff_threshold) knee_xs.insert(xs[k]);
                    if (sec_diff[k + 1] >= opts.second_diff_threshold) knee_xs.insert(xs[k + 1]);
                    if (sharp_jump) knee_xs.insert(xs[k + 1]);
                }
            }

            if (new_indices.empty()) break;
            for (size_t mid : new_indices) {
                if (evaluated.find(mid) == evaluated.end()) {
                    evaluated.emplace(mid, eval_fn(candidates[mid]));
                    ++out.refined_added;
                }
            }
        }
    }

    out.points.reserve(evaluated.size());
    for (auto& kv : evaluated) {
        out.points.push_back(std::move(kv.second));
    }
    out.detected_inflection_x.assign(knee_xs.begin(), knee_xs.end());
    return out;
}

}  // namespace gpucalib
