#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tiger {
namespace {

template <class Weight>
std::uint32_t categorical(std::size_t count, Weight weight, double u) {
    if (!count || count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid categorical distribution extent");
    }
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto value = weight(i);
        if (!std::isfinite(value) || value < 0) {
            throw std::invalid_argument("nonfinite or negative sampling weight");
        }
        sum += value;
    }
    if (!(sum > 0) || !std::isfinite(sum)) {
        throw std::runtime_error("categorical distribution has no finite positive mass");
    }
    const double cut = std::min(u * sum, std::nextafter(sum, 0.0));
    double prefix = 0;
    for (std::size_t i = 0; i < count; ++i) {
        prefix += weight(i);
        if (prefix > cut) {
            return static_cast<std::uint32_t>(i);
        }
    }
    throw std::logic_error("categorical interval did not cover its draw");
}

}

std::uint32_t greedy_token(Input logits, Bytes valid) {
    if (logits.size() != valid.size() || logits.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid vocabulary mask extent");
    }
    float best = -std::numeric_limits<float>::infinity();
    std::uint32_t selected = 0;
    for (std::uint32_t i = 0; i < valid.size(); ++i) {
        if (!valid[i]) {
            continue;
        }
        if (!std::isfinite(logits[i])) {
            throw std::invalid_argument("nonfinite assigned-token sampling logit");
        }
        if (logits[i] > best) {
            best = logits[i];
            selected = i;
        }
    }
    if (!std::isfinite(best)) {
        throw std::invalid_argument("empty sampling mask");
    }
    return selected;
}

void temperature_distribution(Input logits, Bytes valid, double temperature, ProbabilityBuffer out) {
    if (out.size() != logits.size() || !std::isfinite(temperature) || !(temperature > 0)) {
        throw std::invalid_argument("temperature must be positive and finite, with one weight per logit");
    }
    const double best = logits[greedy_token(logits, valid)];
    double sum = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        out[i] = valid[i] ? std::exp((static_cast<double>(logits[i]) - best) / temperature) : 0;
        sum += out[i];
    }
    for (auto& probability : out) {
        probability /= sum;
    }
}

double Sampler::uniform() {
    // Exactly representable multiples of 2^-53 in [0, 1).
    return static_cast<double>(random_() >> 11) * 0x1p-53;
}

std::uint32_t Sampler::draw(Probability weights) {
    return categorical(weights.size(), [&](std::size_t i) { return weights[i]; }, uniform());
}

bool Sampler::accept(std::uint32_t token, Probability p, Probability q) {
    if (p.size() != q.size() || token >= p.size() || !std::isfinite(p[token]) ||
        p[token] < 0 || !std::isfinite(q[token]) || !(q[token] > 0)) {
        throw std::invalid_argument("invalid proposal probability for sampled token");
    }
    return uniform() < std::min(1.0, p[token] / q[token]);
}

std::uint32_t Sampler::correction(Probability p, Probability q) {
    if (p.size() != q.size()) {
        throw std::invalid_argument("inconsistent residual probability extents");
    }
    return categorical(p.size(), [&](std::size_t i) {
        if (!std::isfinite(p[i]) || !std::isfinite(q[i]) || p[i] < 0 || q[i] < 0) {
            throw std::invalid_argument("invalid residual input probability");
        }
        return std::max(0.0, p[i] - q[i]);
    }, uniform());
}

}
