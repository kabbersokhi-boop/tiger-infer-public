#pragma once

#include "batch.hpp"
#include "head_simd.hpp"

#include <algorithm>
#include <utility>

namespace tiger::detail {

template <class ISA, std::size_t K>
struct BatchAccumulator {
    using Vector = typename ISA::Vector;
    static constexpr auto groups = 32 / ISA::lanes;
    Vector sums[groups][K];
    const float* x;
    std::size_t stride;

    BatchAccumulator(const float* activations, std::size_t width) : x(activations), stride(width) {
        for (auto& group : sums) {
            for (auto& sum : group) {
                sum = ISA::zero();
            }
        }
    }

    template <std::size_t Group, std::size_t... Token>
    void update(Vector decoded, std::size_t column, std::index_sequence<Token...>) noexcept {
        ((sums[Group][Token] = ISA::fma(decoded, x + Token * stride + column, sums[Group][Token])), ...);
    }

    template <std::size_t Half>
    void add(__m128i bytes, float scale, std::size_t column) noexcept {
        constexpr auto tokens = std::make_index_sequence<K>{};
        constexpr auto first = Half * (16 / ISA::lanes);
        update<first>(ISA::decode(bytes, scale), column, tokens);
        if constexpr (ISA::lanes == 8) {
            update<first + 1>(ISA::decode(_mm_srli_si128(bytes, 8), scale), column + 8, tokens);
        }
    }

    float reduce(std::size_t t) const noexcept {
        // Match the single-token kernels for every 32-column group.
        if constexpr (groups == 4) {
            return ISA::reduce(ISA::add(ISA::add(sums[0][t], sums[1][t]),
                                        ISA::add(sums[2][t], sums[3][t])));
        } else {
            return ISA::reduce(ISA::add(sums[0][t], sums[1][t]));
        }
    }

    template <int Group>
    void q6_group(const std::uint8_t* low, const std::uint8_t* high, const std::uint8_t* scales,
                  float factor, std::size_t column) noexcept {
        add<0>(q6_values<Group>(low, high, 0), factor * signed_scale(scales[Group * 2]), column + Group * 32);
        add<1>(q6_values<Group>(low, high, 16), factor * signed_scale(scales[Group * 2 + 1]),
            column + Group * 32 + 16);
    }
};

template <class ISA, TensorType Type, std::size_t K>
[[gnu::noinline]] bool batch_row(const std::uint8_t* block, const float* x, std::size_t width,
                                 float* y, std::size_t y_stride) noexcept {
    BatchAccumulator<ISA, K> acc(x, width);
    constexpr std::size_t columns = Type == TensorType::q6_k ? 256 : 32;
    constexpr std::size_t bytes = Type == TensorType::q6_k ? 210 : Type == TensorType::q8_0 ? 34 : 18;
    for (std::size_t i = 0; i < width; i += columns, block += bytes) {
        const auto bits = scale_bits(block + (Type == TensorType::q6_k ? 208 : 0));
        if (!finite_scale(bits)) {
            return false;
        }
        const float scale = _cvtsh_ss(bits);
        if constexpr (Type == TensorType::q8_0) {
            acc.template add<0>(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2)), scale, i);
            acc.template add<1>(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 18)), scale, i + 16);
        } else if constexpr (Type == TensorType::q4_0) {
            const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2));
            const auto mask = _mm_set1_epi8(15);
            const auto center = _mm_set1_epi8(8);
            acc.template add<0>(_mm_sub_epi8(_mm_and_si128(packed, mask), center), scale, i);
            acc.template add<1>(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask), center), scale, i + 16);
        } else {
            for (std::size_t half = 0; half < 2; ++half) {
                const auto* lo = block + half * 64;
                const auto* hi = block + 128 + half * 32;
                const auto* scales = block + 192 + half * 8;
                const auto start = i + half * 128;
                acc.template q6_group<0>(lo, hi, scales, scale, start);
                acc.template q6_group<1>(lo, hi, scales, scale, start);
                acc.template q6_group<2>(lo, hi, scales, scale, start);
                acc.template q6_group<3>(lo, hi, scales, scale, start);
            }
        }
    }
    for (std::size_t t = 0; t < K; ++t) {
        y[t * y_stride] = acc.reduce(t);
    }
    return true;
}

template <class ISA, TensorType Type, std::size_t... I>
auto batch_variants(std::index_sequence<I...>) {
    return std::array{&batch_row<ISA, Type, I + 1>...};
}

template <class ISA>
void parallel_batch(TensorType type, Bytes weights, std::size_t width, std::size_t rows,
                    std::size_t batch, Input x, Output y, std::size_t y_stride) {
    constexpr auto sizes = std::make_index_sequence<ISA::tile>{};
    const auto variants = type == TensorType::q4_0 ? batch_variants<ISA, TensorType::q4_0>(sizes)
        : type == TensorType::q8_0 ? batch_variants<ISA, TensorType::q8_0>(sizes)
                                   : batch_variants<ISA, TensorType::q6_k>(sizes);
    const auto stride = weights.size() / rows;
    parallel_rows(rows, [&](std::size_t row) {
        for (std::size_t t = 0; t < batch; t += ISA::tile) {
            const auto k = std::min(ISA::tile, batch - t);
            if (!variants[k - 1](weights.data() + row * stride, x.data() + t * width, width,
                                 y.data() + t * y_stride + row, y_stride)) {
                return false;
            }
        }
        return true;
    });
}

}
