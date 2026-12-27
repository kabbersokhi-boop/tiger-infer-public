#include "internal.hpp"

#include <algorithm>
#include <cstdint>

namespace tiger::detail {
void gemv_avx2_impl(Bytes, std::size_t, Input, Output, bool);
void gemv_avx512_impl(Bytes, std::size_t, Input, Output, bool);
void rmsnorm_avx2_impl(Input, Input, double, Output);
}

namespace tiger {

std::size_t packed_size(std::size_t rows, std::size_t columns) {
    if (rows == 0 || columns == 0 || columns % Q4Block::values != 0) {
        throw std::invalid_argument("rows must be positive and columns a positive multiple of 32");
    }
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    const auto row_bytes = columns / Q4Block::values * Q4Block::bytes;
    if (columns > limit / sizeof(float) || rows > limit / sizeof(float) || rows > limit / row_bytes) {
        throw std::overflow_error("matrix or vector byte size exceeds addressable range");
    }
    return rows * row_bytes;
}

void gemv_avx2(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y) {
    detail::require_avx2();
    const auto wide = detail::validate_gemv(weights, rows, columns, x, y);
    detail::gemv_avx2_impl(weights, columns / 32 * Q4Block::bytes, x, y, wide);
}

void gemv_avx512(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y) {
    detail::require_avx512();
    const auto wide = detail::validate_gemv(weights, rows, columns, x, y);
    detail::gemv_avx512_impl(weights, columns / 32 * Q4Block::bytes, x, y, wide);
}

void rmsnorm_avx2(Input x, Input weights, double epsilon, Output y) {
    detail::require_avx2();
    detail::validate_rmsnorm(x, weights, epsilon, y);
    detail::rmsnorm_avx2_impl(x, weights, epsilon, y);
}

namespace detail {

void disallow_overlap(const void* input, std::size_t input_bytes,
                      const void* output, std::size_t output_bytes) {
    const auto a = reinterpret_cast<std::uintptr_t>(input);
    const auto b = reinterpret_cast<std::uintptr_t>(output);
    if (a <= b ? b - a < input_bytes : a - b < output_bytes) {
        throw std::invalid_argument("output must not overlap any input");
    }
}

bool validate_gemv(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y) {
    if (weights.size() != packed_size(rows, columns) || x.size() != columns || y.size() != rows) {
        throw std::invalid_argument("GEMV buffer lengths must exactly match the matrix dimensions");
    }
    disallow_overlap(weights.data(), weights.size_bytes(), y.data(), y.size_bytes());
    disallow_overlap(x.data(), x.size_bytes(), y.data(), y.size_bytes());
    float max_abs = 0.0f;
    for (const float value : x) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("GEMV activations must be finite");
        }
        max_abs = std::max(max_abs, std::abs(value));
    }
    // Bound every FP32 partial sum by the largest possible absolute dot product.
    constexpr double max_weight = 65504.0 * 8.0;
    return static_cast<double>(max_abs) * max_weight * static_cast<double>(columns) >
        static_cast<double>(std::numeric_limits<float>::max()) / 2.0;
}

void validate_elementwise(Input x, Input weights, Output y) {
    if (x.empty() || x.size() != weights.size() || x.size() != y.size() ||
        x.size() > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float)) {
        throw std::invalid_argument("elementwise buffers must have the same positive addressable length");
    }
    disallow_overlap(x.data(), x.size_bytes(), y.data(), y.size_bytes());
    disallow_overlap(weights.data(), weights.size_bytes(), y.data(), y.size_bytes());
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(weights[i])) {
            throw std::invalid_argument("elementwise inputs must be finite");
        }
    }
}

void validate_rmsnorm(Input x, Input weights, double epsilon, Output y) {
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    }
    validate_elementwise(x, weights, y);
}

float round_float(double value) noexcept {
    // Round-to-nearest overflow boundary for binary32.
    if (value >= 0x1.ffffffp127) {
        return std::numeric_limits<float>::infinity();
    }
    if (value <= -0x1.ffffffp127) {
        return -std::numeric_limits<float>::infinity();
    }
    constexpr double max = std::numeric_limits<float>::max();
    return static_cast<float>(std::clamp(value, -max, max));
}

}
}
