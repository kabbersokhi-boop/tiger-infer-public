#include "head_simd.hpp"

namespace tiger::detail {
namespace {

inline void add16(__m128i bytes, const float* x, float scale, __m256& a, __m256& b) noexcept {
    const auto d = _mm256_set1_ps(scale);
    const auto low = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), d);
    const auto high = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes, 8))), d);
    a = _mm256_fmadd_ps(low, _mm256_loadu_ps(x), a);
    b = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + 8), b);
}

inline float reduce8(__m256 x) noexcept {
    const auto halves = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    const auto pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 1)));
}

[[gnu::noinline]] bool q8_avx2_row(const std::uint8_t* block, Input x, float& y) noexcept {
    auto a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (std::size_t i = 0; i < x.size(); i += 32, block += 34) {
        const auto bits = scale_bits(block);
        if (!finite_scale(bits)) {
            return false;
        }
        const float scale = _cvtsh_ss(bits);
        add16(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 2)), x.data() + i, scale, a, b);
        add16(_mm_loadu_si128(reinterpret_cast<const __m128i_u*>(block + 18)), x.data() + i + 16, scale, c, d);
    }
    y = reduce8(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
    return true;
}

template <int Group>
inline void add_group(const std::uint8_t* lo, const std::uint8_t* hi, const std::uint8_t* scales,
                      const float* x, float d, __m256& a, __m256& b, __m256& c, __m256& e) noexcept {
    add16(q6_values<Group>(lo, hi, 0), x + 32 * Group, d * signed_scale(scales[2 * Group]), a, b);
    add16(q6_values<Group>(lo, hi, 16), x + 32 * Group + 16, d * signed_scale(scales[2 * Group + 1]), c, e);
}

[[gnu::noinline]] bool q6_avx2_row(const std::uint8_t* block, Input x, float& y) noexcept {
    auto a = _mm256_setzero_ps(), b = a, c = a, e = a;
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
            add_group<0>(lo, hi, scales, values, scale, a, b, c, e);
            add_group<1>(lo, hi, scales, values, scale, a, b, c, e);
            add_group<2>(lo, hi, scales, values, scale, a, b, c, e);
            add_group<3>(lo, hi, scales, values, scale, a, b, c, e);
        }
    }
    y = reduce8(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, e)));
    return true;
}

}

void head_avx2(TensorType type, Bytes weights, std::size_t stride, Input x, Output y) {
    const auto kernel = type == TensorType::q8_0 ? q8_avx2_row : q6_avx2_row;
    parallel_rows(y.size(), [&](std::size_t row) { return kernel(weights.data() + row * stride, x, y[row]); });
}

}
