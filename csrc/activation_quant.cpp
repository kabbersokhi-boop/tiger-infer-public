#include "activation_quant.hpp"
#include "internal.hpp"

#include <algorithm>

namespace tiger {
namespace {

std::size_t workspace_bytes(std::size_t columns) {
    (void)packed_size(1, columns);
    return columns / Q4Block::values * sizeof(ActivationBlock);
}

double half_scale(std::uint16_t bits) noexcept {
    const int exponent = (bits >> 10) & 31;
    const int mantissa = (bits & 1023) + (exponent ? 1024 : 0);
    const double value = std::ldexp(static_cast<double>(mantissa), std::max(exponent, 1) - 25);
    return bits & 0x8000u ? -value : value;
}

int scalar_dot(const std::uint8_t* quants, const ActivationBlock& activation) noexcept {
    int sum = 0;
    for (std::size_t i = 0; i < 16; ++i) {
        sum += (static_cast<int>(quants[i] & 15) - 8) * activation.codes[i];
        sum += (static_cast<int>(quants[i] >> 4) - 8) * activation.codes[i + 16];
    }
    return sum;
}

}

void detail::require_vnni() {
    const auto caps = hardware();
    if (!caps.vnni) {
        throw std::runtime_error("experimental INT8 requires AVX-512 VNNI and OS vector state");
    }
    require_tigerlake();
}

Q4ActivationWorkspace::Q4ActivationWorkspace(std::size_t max_columns)
    : reservation_(workspace_bytes(max_columns)), blocks_(max_columns / Q4Block::values) {}

void Q4ActivationWorkspace::prepare(Input input) {
    active_ = 0;
    const auto count = input.size() / Q4Block::values;
    if (!count || input.size() % Q4Block::values || count > blocks_.size()) {
        throw std::invalid_argument("INT8 input must fit the workspace and contain complete 32-value blocks");
    }
    if (!detail::canonical_fp_environment()) {
        throw std::invalid_argument("INT8 quantization requires round-to-nearest with gradual underflow");
    }
    detail::disallow_overlap(input.data(), input.size_bytes(), blocks_.data(), blocks_.size() * sizeof(ActivationBlock));
    for (std::size_t b = 0; b < count; ++b) {
        const auto values = input.subspan(b * Q4Block::values, Q4Block::values);
        double peak = 0;
        for (const float x : values) {
            if (!std::isfinite(x)) {
                throw std::invalid_argument("INT8 activations must be finite");
            }
            peak = std::max(peak, std::abs(static_cast<double>(x)));
        }
        auto& block = blocks_[b];
        block.correction = 0;
        if (peak == 0) {
            block.codes.fill(0);
            block.scale = 1;
            continue;
        }
        block.scale = peak / 127.0;
        for (std::size_t j = 0; j < Q4Block::values; ++j) {
            const double magnitude = std::abs(static_cast<double>(values[j])) * 127.0 / peak;
            const int nearest = std::min(127, static_cast<int>(magnitude + 0.5));
            const int code = values[j] < 0 ? -nearest : nearest;
            block.codes[j] = static_cast<std::int8_t>(code);
            block.correction += code * 8;
        }
    }
    active_ = count;
}

void Q4ActivationWorkspace::gemv(Bytes weights, Output output, Int8Dot kernel) const {
    const auto columns = active_ * Q4Block::values;
    if (weights.size() != packed_size(output.size(), columns)) {
        throw std::invalid_argument("INT8 matrix and output dimensions do not match prepared activations");
    }
    const auto stride = active_ * Q4Block::bytes;
    if (!detail::canonical_fp_environment()) {
        throw std::invalid_argument("INT8 projection requires round-to-nearest with gradual underflow");
    }
    detail::disallow_overlap(weights.data(), weights.size_bytes(), output.data(), output.size_bytes());
    detail::disallow_overlap(blocks_.data(), blocks_.size() * sizeof(ActivationBlock),
                             output.data(), output.size_bytes());
    if (kernel == Int8Dot::vnni) {
        detail::require_vnni();
        return detail::gemv_vnni_impl(weights, stride, blocks(), output);
    }
    for (std::size_t row = 0; row < output.size(); ++row) {
        auto packed = weights.data() + row * stride;
        double sum = 0;
        for (const auto& activation : blocks()) {
            const auto bits = scale_bits(packed);
            if (!finite_scale(bits)) {
                throw std::invalid_argument("Q4_0 scale must be finite");
            }
            sum += (half_scale(bits) * activation.scale) * scalar_dot(packed + 2, activation);
            packed += Q4Block::bytes;
        }
        output[row] = detail::round_float(sum);
    }
}

}
