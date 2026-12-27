#include "decoding_policy.hpp"

#include <algorithm>

namespace tiger {
namespace {

double ewma(double old, double value, unsigned samples) noexcept {
    return samples == 0 ? value : old * 0.75 + value * 0.25;
}

}

double AdaptivePolicy::emitted(const Estimate& e, std::size_t k) {
    double survival = 1, accepted = 0;
    for (std::size_t i = 0; i < k && e.reached[i] > 0; ++i) {
        survival *= e.accepted[i] / e.reached[i];
        accepted += survival;
    }
    return accepted + e.extra;
}

PolicyChoice AdaptivePolicy::choose(std::size_t cap, std::size_t remaining) const {
    if (retired_) {
        return {0, "speculation retired after measured losses"};
    }
    if (baseline_ < 2) {
        return {0, "measure target-only baseline"};
    }
    // Bound exploration and leave output budget to spend on the winning policy.
    if (probes_ < 2 && remaining >= 6) {
        const auto k = std::min(cap, probes_ == 0 ? std::size_t{2} : std::size_t{4});
        return {k, "bounded speculative probe"};
    }
    double best_ratio = 0;
    std::size_t best = 0;
    for (std::size_t k = 1; k <= std::min(cap, remaining); ++k) {
        const auto& e = estimates_[k];
        if (!e.rounds || !(e.wall_ms > 0)) {
            continue;
        }
        const auto ratio = serial_ms_ * emitted(e, k) / e.wall_ms;
        const double margin = k == selected_ ? 1.05 : 1.15;
        if (ratio > margin && ratio > best_ratio) {
            best = k;
            best_ratio = ratio;
        }
    }
    return best ? PolicyChoice{best, "measured speculative throughput"} :
        PolicyChoice{0, "insufficient measured gain or output budget"};
}

void AdaptivePolicy::observe_serial(double wall_ms) noexcept {
    serial_ms_ = ewma(serial_ms_, wall_ms, baseline_++);
    selected_ = 0;
}

void AdaptivePolicy::observe_round(std::size_t k, std::size_t proposed, std::size_t accepted,
                                  std::size_t count, double wall_ms, double compute_ms) noexcept {
    auto& e = estimates_[k];
    for (std::size_t i = 0; i < k; ++i) {
        e.reached[i] = e.reached[i] * 0.75 + (i < proposed && i <= accepted);
        e.accepted[i] = e.accepted[i] * 0.75 + (i < accepted);
    }
    e.wall_ms = ewma(e.wall_ms, wall_ms, e.rounds);
    e.compute_ms = ewma(e.compute_ms, compute_ms, e.rounds);
    e.extra = ewma(e.extra, static_cast<double>(count - accepted), e.rounds++);
    ++probes_;
    selected_ = k;
    losses_ = count * serial_ms_ < wall_ms ? losses_ + 1 : 0;
    retired_ = losses_ >= 2;
}

std::size_t lookup_candidates(std::span<const std::uint32_t> history, std::span<std::uint32_t> out) {
    const auto count = history.size();
    // Prefer longer, then more recent non-overlapping matches.
    for (auto n = std::min(count / 2, std::size_t{8}); n >= 2; --n) {
        const auto suffix = history.last(n);
        for (auto end = count - n; end > n; --end) {
            const auto prefix = history.subspan(end - n - 1, n);
            if (std::ranges::equal(prefix, suffix)) {
                const auto following = history.subspan(end - 1, count - n - (end - 1));
                const auto size = std::min(out.size(), following.size());
                std::copy_n(following.begin(), size, out.begin());
                return size;
            }
        }
    }
    return 0;
}

}
