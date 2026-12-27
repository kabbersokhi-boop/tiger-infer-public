#pragma once

#include "batch.hpp"

#include <array>
#include <cstdint>
#include <string_view>

namespace tiger {

struct PolicyChoice {
    std::size_t k{};
    std::string_view reason;
};

class AdaptivePolicy {
public:
    PolicyChoice choose(std::size_t cap, std::size_t remaining) const;
    void observe_serial(double wall_ms) noexcept;
    void observe_round(std::size_t k, std::size_t proposed, std::size_t accepted,
                       std::size_t emitted, double wall_ms, double compute_ms) noexcept;

private:
    struct Estimate {
        std::array<double, max_batch> reached{}, accepted{};
        double wall_ms{}, compute_ms{}, extra{};
        unsigned rounds{};
    };
    static double emitted(const Estimate& estimate, std::size_t k);
    std::array<Estimate, max_batch + 1> estimates_{};
    double serial_ms_{};
    std::size_t selected_{};
    unsigned probes_{}, losses_{}, baseline_{};
    bool retired_{};
};

std::size_t lookup_candidates(std::span<const std::uint32_t> history,
                              std::span<std::uint32_t> out);

}
