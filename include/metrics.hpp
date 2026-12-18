#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <numeric>
#include <vector>

namespace demo {

struct LatencySummary {
  std::size_t count = 0;
  double min_ms = 0;
  double avg_ms = 0;
  double p50_ms = 0;
  double p95_ms = 0;
  double p99_ms = 0;
  double max_ms = 0;
};

class LatencyMetrics {
public:
  void add(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    samples_.push_back(ms);
  }

  std::size_t count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return samples_.size();
  }

  LatencySummary summary() const {
    std::vector<double> sorted;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      sorted = samples_;
    }
    LatencySummary out;
    out.count = sorted.size();
    if (sorted.empty())
      return out;
    std::sort(sorted.begin(), sorted.end());
    const double sum = std::accumulate(sorted.begin(), sorted.end(), 0.0);
    out.min_ms = sorted.front();
    out.avg_ms = sum / static_cast<double>(sorted.size());
    out.max_ms = sorted.back();
    out.p50_ms = percentile(sorted, 50.0);
    out.p95_ms = percentile(sorted, 95.0);
    out.p99_ms = percentile(sorted, 99.0);
    return out;
  }

private:
  static double percentile(const std::vector<double> &sorted, double p) {
    if (sorted.empty())
      return 0;
    const double rank = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(rank));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(rank));
    if (lo == hi)
      return sorted[lo];
    const double t = rank - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
  }

  mutable std::mutex mutex_;
  std::vector<double> samples_;
};

} // namespace demo
