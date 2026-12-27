#pragma once

#include "kernels.hpp"

#include <random>

namespace tiger {

using Probability = std::span<const double>;
using ProbabilityBuffer = std::span<double>;

// Valid slots must have finite logits. The mask, not an infinity sentinel,
// defines which tokens participate in the distribution.
void temperature_distribution(Input logits, Bytes valid, double temperature, ProbabilityBuffer out);
std::uint32_t greedy_token(Input logits, Bytes valid);

class Sampler {
public:
    explicit Sampler(std::uint64_t seed) : random_(seed) {}
    double uniform();
    std::uint32_t draw(Probability weights);
    bool accept(std::uint32_t token, Probability p, Probability q);
    std::uint32_t correction(Probability p, Probability q);

private:
    std::mt19937_64 random_;
};

}
