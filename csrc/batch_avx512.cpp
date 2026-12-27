#include "batch_simd.hpp"

namespace tiger::detail {
namespace {

struct AVX512 {
    using Vector = __m512;
    static constexpr std::size_t lanes = 16, tile = 8;
    static Vector zero() noexcept { return _mm512_setzero_ps(); }
    static Vector add(Vector a, Vector b) noexcept { return _mm512_add_ps(a, b); }
    static Vector decode(__m128i packed, float scale) noexcept {
        return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(packed)), _mm512_set1_ps(scale));
    }
    static Vector fma(Vector w, const float* x, Vector acc) noexcept {
        return _mm512_fmadd_ps(w, _mm512_loadu_ps(x), acc);
    }
    static float reduce(Vector x) noexcept { return _mm512_reduce_add_ps(x); }
};

}

void batch_avx512(TensorType type, Bytes w, std::size_t width, std::size_t rows,
                  std::size_t batch, Input x, Output y, std::size_t stride) {
    parallel_batch<AVX512>(type, w, width, rows, batch, x, y, stride);
}

}
