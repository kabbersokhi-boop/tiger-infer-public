#include "batch_simd.hpp"

namespace tiger::detail {
namespace {

struct AVX2 {
    using Vector = __m256;
    static constexpr std::size_t lanes = 8, tile = 3;
    static Vector zero() noexcept { return _mm256_setzero_ps(); }
    static Vector add(Vector a, Vector b) noexcept { return _mm256_add_ps(a, b); }
    static Vector decode(__m128i packed, float scale) noexcept {
        return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(packed)), _mm256_set1_ps(scale));
    }
    static Vector fma(Vector w, const float* x, Vector acc) noexcept {
        return _mm256_fmadd_ps(w, _mm256_loadu_ps(x), acc);
    }
    static float reduce(Vector x) noexcept {
        const auto h = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        const auto p = _mm_add_ps(h, _mm_movehl_ps(h, h));
        return _mm_cvtss_f32(_mm_add_ss(p, _mm_shuffle_ps(p, p, 1)));
    }
};

}

void batch_avx2(TensorType type, Bytes w, std::size_t width, std::size_t rows,
                std::size_t batch, Input x, Output y, std::size_t stride) {
    parallel_batch<AVX2>(type, w, width, rows, batch, x, y, stride);
}

}
