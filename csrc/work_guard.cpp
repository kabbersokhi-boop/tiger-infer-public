#include "work_guard.hpp"
#include "inference_error.hpp"
#include "mapped_file.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace tiger {
namespace {

int temperature(const std::filesystem::path& path) {
    int value{};
    return (std::ifstream(path) >> value) && value > 0 && value < 150'000 ? value : -1;
}

std::uint64_t swapout() {
    std::ifstream file("/proc/vmstat");
    std::string key;
    std::uint64_t value;
    while (file >> key >> value) {
        if (key == "pswpout") {
            return value;
        }
    }
    throw MemoryAbort("cannot read system swap-out counters");
}

void cancellation(const std::atomic<bool>* flag) {
    if (flag && flag->load(std::memory_order_relaxed)) {
        throw Cancelled("inference cancelled");
    }
}

}

ThermalAction thermal_action(int temperature, int stop, int critical) noexcept {
    if (temperature < 0 || temperature >= critical) {
        return ThermalAction::abort;
    }
    return temperature >= stop ? ThermalAction::pause : ThermalAction::proceed;
}

WorkGuard::WorkGuard(bool enabled, int pause_limit) : enabled_(enabled), pause_(pause_limit) {
    if (pause_limit < 76'000 || pause_limit > 86'000) {
        throw std::invalid_argument("thermal pause limit must be within 76–86 C");
    }
    if (!enabled_) {
        return;
    }
    for (const auto& zone : std::filesystem::directory_iterator("/sys/class/thermal")) {
        std::string type;
        std::ifstream(zone.path() / "type") >> type;
        if (type != "x86_pkg_temp" && type != "TCPU") {
            continue;
        }
        if (temperature(zone.path() / "temp") > 0) {
            sensors_.push_back(zone.path() / "temp");
        }
        for (const auto& entry : std::filesystem::directory_iterator(zone.path())) {
            const auto name = entry.path().filename().string();
            if (!name.starts_with("trip_point_") || !name.ends_with("_type")) {
                continue;
            }
            std::string kind;
            std::ifstream(entry.path()) >> kind;
            const auto trip = temperature(zone.path() / (name.substr(0, name.size() - 4) + "temp"));
            if (trip > 0 && (kind == "passive" || kind == "hot" || kind == "critical")) {
                pause_ = std::min(pause_, trip - 5000);
                if (kind != "passive") {
                    critical_ = std::min(critical_, trip);
                }
            }
        }
    }
    for (const auto& hwmon : std::filesystem::directory_iterator("/sys/class/hwmon")) {
        for (const auto& entry : std::filesystem::directory_iterator(hwmon.path())) {
            const auto name = entry.path().filename().string();
            if (!name.ends_with("_label")) {
                continue;
            }
            std::string label;
            std::getline(std::ifstream(entry.path()), label);
            if (!label.starts_with("Package id ")) {
                continue;
            }
            const auto base = name.substr(0, name.size() - 6);
            if (temperature(hwmon.path() / (base + "_input")) > 0) {
                sensors_.push_back(hwmon.path() / (base + "_input"));
            }
            const auto trip = temperature(hwmon.path() / (base + "_crit"));
            if (trip > 0) {
                pause_ = std::min(pause_, trip - 5000);
                critical_ = std::min(critical_, trip);
            }
        }
    }
    resume_ = std::min(resume_, pause_ - 10'000);
    if (sensors_.empty()) {
        throw ThermalAbort("package temperature telemetry unavailable");
    }
    initial_swapout_ = swapout();
}

int WorkGuard::sample() {
    int value = -1;
    for (const auto& path : sensors_) {
        value = std::max(value, temperature(path));
    }
    ++metrics_.samples;
    metrics_.peak_millicelsius = std::max(metrics_.peak_millicelsius, value);
    return value;
}

void WorkGuard::check_memory() {
    const auto process = process_memory();
    const auto counter = swapout();
    metrics_.swapout_pages = counter >= initial_swapout_ ? counter - initial_swapout_ : 0;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    std::size_t available = 0;
    while (std::getline(meminfo, line)) {
        if (line.starts_with("MemAvailable:")) {
            available = std::stoull(line.substr(13)) * 1024;
            break;
        }
    }
    constexpr auto mib = 1024u * 1024u;
    if (process.rss >= engine_ceiling || process.swap || available < 512 * mib ||
        (metrics_.swapout_pages > 0 && available < 1024 * mib) || (metrics_.swapout_pages > 1024 && available < 1536 * mib)) {
        memory_aborted_ = true;
        throw MemoryAbort("sustained workload memory guard: RSS=" + std::to_string(process.rss) +
                                 ", process swap=" + std::to_string(process.swap) +
                                 ", host available=" + std::to_string(available) +
                                 ", host swap-out pages=" + std::to_string(metrics_.swapout_pages));
    }
}

void WorkGuard::check(const std::atomic<bool>* cancelled, bool force) {
    using namespace std::chrono;
    cancellation(cancelled);
    if (!enabled_) {
        return;
    }
    if (memory_aborted_) {
        throw MemoryAbort("sustained workload previously stopped by its memory guard");
    }
    if (thermal_aborted_) {
        throw ThermalAbort("sustained workload previously stopped by its thermal guard");
    }
    auto now = steady_clock::now();
    if (force || now >= next_memory_) {
        check_memory();
        next_memory_ = now + milliseconds(250);
    }
    if (!force && now < next_sample_) {
        return;
    }
    int value = sample();
    const auto action = thermal_action(value, pause_, critical_);
    if (action == ThermalAction::abort) {
        thermal_aborted_ = true;
        throw ThermalAbort("sustained workload stopped at the thermal limit or lost telemetry");
    }
    if (action == ThermalAction::pause) {
        const auto start = now;
        ++metrics_.pauses;
        auto report_wait = [&] {
            metrics_.cooldown_ms += duration<double, std::milli>(steady_clock::now() - start).count();
        };
        try {
            do {
                if (now - start >= seconds(30) || metrics_.pauses > 64 || metrics_.cooldown_ms > 120'000) {
                    thermal_aborted_ = true;
                    throw ThermalAbort("thermal cooldown budget exhausted");
                }
                std::this_thread::sleep_for(milliseconds(250));
                cancellation(cancelled);
                now = steady_clock::now();
                value = sample();
                if (thermal_action(value, pause_, critical_) == ThermalAction::abort) {
                    thermal_aborted_ = true;
                    throw ThermalAbort("thermal limit or lost telemetry during cooldown");
                }
            } while (value >= resume_);
            check_memory();
        } catch (...) {
            report_wait();
            throw;
        }
        report_wait();
    }
    // Near the pause threshold, leave a short idle interval before the
    // next matrix kernel so a hot target can avoid repeated hard cooldowns.
    if (value >= pause_ - 6000 && value < pause_) {
        if (metrics_.cooldown_ms > 120'000) {
            thermal_aborted_ = true;
            throw ThermalAbort("thermal pacing budget exhausted");
        }
        const auto start = steady_clock::now();
        std::this_thread::sleep_for(milliseconds(8 + (value - (pause_ - 6000)) / 500));
        now = steady_clock::now();
        const auto paced = duration<double, std::milli>(now - start).count();
        metrics_.cooldown_ms += paced;
        metrics_.pacing_ms += paced;
        ++metrics_.paced_waits;
        cancellation(cancelled);
        next_sample_ = now;
    } else {
        next_sample_ = now + milliseconds(5);
    }
}

}
