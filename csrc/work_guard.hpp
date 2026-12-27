#pragma once

#include <atomic>
#include <chrono>
#include <filesystem>
#include <vector>

namespace tiger {

enum class ThermalAction { proceed, pause, abort };
ThermalAction thermal_action(int millidegrees, int stop, int critical) noexcept;

struct GuardMetrics {
    double cooldown_ms{}, pacing_ms{};
    int peak_millicelsius{-1};
    unsigned samples{};
    unsigned pauses{};
    unsigned paced_waits{};
    std::uint64_t swapout_pages{};
};

class WorkGuard {
public:
    explicit WorkGuard(bool enabled = true, int pause_limit = 86'000);
    void check(const std::atomic<bool>* cancelled = nullptr, bool force = false);
    const GuardMetrics& metrics() const noexcept { return metrics_; }
    int pause_millicelsius() const noexcept { return pause_; }
    int resume_millicelsius() const noexcept { return resume_; }
    int abort_millicelsius() const noexcept { return critical_; }

private:
    int sample();
    void check_memory();
    bool enabled_;
    bool memory_aborted_{}, thermal_aborted_{};
    std::vector<std::filesystem::path> sensors_;
    int pause_{86'000};
    int resume_{76'000};
    int critical_{100'000};
    GuardMetrics metrics_;
    std::chrono::steady_clock::time_point next_sample_{};
    std::chrono::steady_clock::time_point next_memory_{};
    std::uint64_t initial_swapout_{};
};

}
