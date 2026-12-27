#include "internal.hpp"

#include <immintrin.h>

namespace tiger::detail {
namespace {

__m256 accumulate8(__m128i nibbles, const float* x, __m256 scale, __m256 sum) noexcept {
    const auto centered = _mm256_sub_epi32(_mm256_cvtepu8_epi32(nibbles), _mm256_set1_epi32(8));
    const auto weights = _mm256_mul_ps(_mm256_cvtepi32_ps(centered), scale);
    return _mm256_fmadd_ps(weights, _mm256_loadu_ps(x), sum);
}

float sum8(__m256 values) noexcept {
    const auto lanes = _mm_add_ps(_mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    const auto pairs = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
}

[[gnu::noinline]] bool avx2_row(const std::uint8_t* block, Input x, float& output) noexcept {
    auto sum0 = _mm256_setzero_ps();
    auto sum1 = sum0;
    auto sum2 = sum0;
    auto sum3 = sum0;
    const auto mask = _mm_set1_epi8(15);
    for (std::size_t j = 0; j < x.size(); j += 32, block += Q4Block::bytes) {
        const auto bits = scale_bits(block);
        if (!finite_scale(bits)) {
            return false;
        }
        const auto scale = _mm256_set1_ps(_cvtsh_ss(bits));
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2));
        const auto low = _mm_and_si128(packed, mask);
        const auto high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        sum0 = accumulate8(low, x.data() + j, scale, sum0);
        sum1 = accumulate8(_mm_srli_si128(low, 8), x.data() + j + 8, scale, sum1);
        sum2 = accumulate8(high, x.data() + j + 16, scale, sum2);
        sum3 = accumulate8(_mm_srli_si128(high, 8), x.data() + j + 24, scale, sum3);
    }
    output = sum8(_mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3)));
    return true;
}

}

void gemv_avx2_impl(Bytes weights, std::size_t row_bytes, Input x, Output y, bool wide) {
    const auto row_kernel = wide ? gemv_scalar_row : avx2_row;
    parallel_rows(y.size(), [&](std::size_t row) {
        return row_kernel(weights.data() + row * row_bytes, x, y[row]);
    });
}

void rmsnorm_avx2_impl(Input x, Input weights, double epsilon, Output y) {
    auto squares = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; x.size() - i >= 4; i += 4) {
        const auto value = _mm256_cvtps_pd(_mm_loadu_ps(x.data() + i));
        squares = _mm256_fmadd_pd(value, value, squares);
    }
    alignas(32) double partial[4];
    _mm256_store_pd(partial, squares);
    double sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    for (; i < x.size(); ++i) {
        const double value = x[i];
        sum += value * value;
    }

    const double inv_rms = 1.0 / std::sqrt(sum / static_cast<double>(x.size()) + epsilon);
    const auto factor = _mm256_set1_pd(inv_rms);
    i = 0;
    for (; x.size() - i >= 4; i += 4) {
        const auto value = _mm256_cvtps_pd(_mm_loadu_ps(x.data() + i));
        const auto weight = _mm256_cvtps_pd(_mm_loadu_ps(weights.data() + i));
        const auto result = _mm256_mul_pd(_mm256_mul_pd(value, factor), weight);
        _mm_storeu_ps(y.data() + i, _mm256_cvtpd_ps(result));
    }
    for (; i < x.size(); ++i) {
        y[i] = round_float((static_cast<double>(x[i]) * inv_rms) * weights[i]);
    }
}

}
