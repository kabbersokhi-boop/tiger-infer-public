#include "internal.hpp"

#include <bit>

namespace tiger {
namespace {

float decode_scale(std::uint16_t bits) noexcept {
    const int fraction = bits & 1023;
    const int exponent = (bits >> 10) & 31;
    const float magnitude = exponent == 0
        ? std::ldexp(static_cast<float>(fraction), -24)
        : std::bit_cast<float>(static_cast<std::uint32_t>(((exponent + 112) << 23) | (fraction << 13)));
    return bits & 0x8000u ? -magnitude : magnitude;
}

int nibble(const std::uint8_t* packed, std::size_t j) noexcept {
    return static_cast<int>(j < 16 ? packed[j] & 15 : packed[j - 16] >> 4) - 8;
}

}

std::array<float, 32> decode_q4_0(std::span<const std::uint8_t, 18> block) {
    const auto bits = scale_bits(block.data());
    if (!finite_scale(bits)) {
        throw std::invalid_argument("Q4_0 scale must be finite");
    }
    const float scale = decode_scale(bits);
    std::array<float, 32> result{};
    for (std::size_t j = 0; j < result.size(); ++j) {
        result[j] = static_cast<float>(nibble(block.data() + 2, j)) * scale;
    }
    return result;
}

bool detail::gemv_scalar_row(const std::uint8_t* weights, Input x, float& output) noexcept {
    double sum = 0.0;
    for (std::size_t column = 0; column < x.size(); column += Q4Block::values) {
        const auto bits = scale_bits(weights);
        if (!finite_scale(bits)) {
            return false;
        }
        const double scale = decode_scale(bits);
        for (std::size_t j = 0; j < Q4Block::values; ++j) {
            sum += (scale * nibble(weights + 2, j)) * static_cast<double>(x[column + j]);
        }
        weights += Q4Block::bytes;
    }
    output = round_float(sum);
    return true;
}

void gemv_scalar(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y) {
    detail::validate_gemv(weights, rows, columns, x, y);
    const auto row_bytes = columns / Q4Block::values * Q4Block::bytes;
    for (std::size_t row = 0; row < rows; ++row) {
        if (!detail::gemv_scalar_row(weights.data() + row * row_bytes, x, y[row])) {
            throw std::invalid_argument("Q4_0 scale must be finite");
        }
    }
}

void rmsnorm_scalar(Input x, Input weights, double epsilon, Output y) {
    detail::validate_rmsnorm(x, weights, epsilon, y);
    double sum = 0.0;
    for (const double value : x) {
        sum += value * value;
    }
    const double inv_rms = 1.0 / std::sqrt(sum / static_cast<double>(x.size()) + epsilon);
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = detail::round_float((static_cast<double>(x[i]) * inv_rms) * weights[i]);
    }
}

void swiglu(Input gate, Input up, Output y) {
    detail::validate_elementwise(gate, up, y);
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const double g = gate[i];
        const double e = std::exp(-std::abs(g));
        const double sigmoid = (g < 0.0 ? e : 1.0) / (1.0 + e);
        y[i] = detail::round_float((g * sigmoid) * up[i]);
    }
}

}
