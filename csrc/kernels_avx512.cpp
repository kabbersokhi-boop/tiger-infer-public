#include "internal.hpp"

#include <immintrin.h>

namespace tiger::detail {
namespace {

[[gnu::noinline]] bool avx512_row(const std::uint8_t* block, Input x, float& output) noexcept {
    auto sum_low = _mm512_setzero_ps();
    auto sum_high = sum_low;
    const auto center = _mm512_set1_epi32(8);
    const auto mask = _mm_set1_epi8(15);
    for (std::size_t j = 0; j < x.size(); j += 32, block += Q4Block::bytes) {
        const auto bits = scale_bits(block);
        if (!finite_scale(bits)) {
            return false;
        }
        const auto scale = _mm512_set1_ps(_cvtsh_ss(bits));
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2));
        const auto low = _mm_and_si128(packed, mask);
        const auto high = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        const auto low_centered = _mm512_sub_epi32(_mm512_cvtepu8_epi32(low), center);
        const auto high_centered = _mm512_sub_epi32(_mm512_cvtepu8_epi32(high), center);
        const auto low_weights = _mm512_mul_ps(_mm512_cvtepi32_ps(low_centered), scale);
        const auto high_weights = _mm512_mul_ps(_mm512_cvtepi32_ps(high_centered), scale);
        sum_low = _mm512_fmadd_ps(low_weights, _mm512_loadu_ps(x.data() + j), sum_low);
        sum_high = _mm512_fmadd_ps(high_weights, _mm512_loadu_ps(x.data() + j + 16), sum_high);
    }
    output = _mm512_reduce_add_ps(_mm512_add_ps(sum_low, sum_high));
    return true;
}

}

void gemv_avx512_impl(Bytes weights, std::size_t row_bytes, Input x, Output y, bool wide) {
    const auto row_kernel = wide ? gemv_scalar_row : avx512_row;
    parallel_rows(y.size(), [&](std::size_t row) {
        return row_kernel(weights.data() + row * row_bytes, x, y[row]);
    });
}

}
