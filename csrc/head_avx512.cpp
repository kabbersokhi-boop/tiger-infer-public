#include "head_simd.hpp"

namespace tiger::detail {
namespace {

inline __m512 add16(__m128i bytes, const float* x, float scale, __m512 sum) noexcept {
    const auto values = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
    const auto weights = _mm512_mul_ps(values, _mm512_set1_ps(scale));
    return _mm512_fmadd_ps(weights, _mm512_loadu_ps(x), sum);
}

[[gnu::noinline]] bool q8_avx512_row(const std::uint8_t* block, Input x, float& y) noexcept {
    auto a = _mm512_setzero_ps(), b = a;
    for (std::size_t i = 0; i < x.size(); i += 32, block += 34) {
        const auto bits = scale_bits(block);
        if (!finite_scale(bits)) {
            return false;
        }
        const float scale = _cvtsh_ss(bits);
        a = add16(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2)), x.data() + i, scale, a);
        b = add16(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 18)), x.data() + i + 16, scale, b);
    }
    y = _mm512_reduce_add_ps(_mm512_add_ps(a, b));
    return true;
}

template <int Group>
inline void add_group(const std::uint8_t* lo, const std::uint8_t* hi, const std::uint8_t* scales,
                      const float* x, float d, __m512& a, __m512& b) noexcept {
    a = add16(q6_values<Group>(lo, hi, 0), x + 32 * Group, d * signed_scale(scales[2 * Group]), a);
    b = add16(q6_values<Group>(lo, hi, 16), x + 32 * Group + 16, d * signed_scale(scales[2 * Group + 1]), b);
}

[[gnu::noinline]] bool q6_avx512_row(const std::uint8_t* block, Input x, float& y) noexcept {
    auto a = _mm512_setzero_ps(), b = a;
    for (std::size_t i = 0; i < x.size(); i += 256, block += 210) {
        const auto bits = scale_bits(block + 208);
        if (!finite_scale(bits)) {
            return false;
        }
        const float scale = _cvtsh_ss(bits);
        for (unsigned half = 0; half < 2; ++half) {
            const auto* lo = block + half * 64;
            const auto* hi = block + 128 + half * 32;
            const auto* scales = block + 192 + half * 8;
            const auto* values = x.data() + i + half * 128;
            add_group<0>(lo, hi, scales, values, scale, a, b);
            add_group<1>(lo, hi, scales, values, scale, a, b);
            add_group<2>(lo, hi, scales, values, scale, a, b);
            add_group<3>(lo, hi, scales, values, scale, a, b);
        }
    }
    y = _mm512_reduce_add_ps(_mm512_add_ps(a, b));
    return true;
}

}

void head_avx512(TensorType type, Bytes weights, std::size_t stride, Input x, Output y) {
    const auto kernel = type == TensorType::q8_0 ? q8_avx512_row : q6_avx512_row;
    parallel_rows(y.size(), [&](std::size_t row) { return kernel(weights.data() + row * stride, x, y[row]); });
}

}
