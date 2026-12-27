#include "activation_quant.hpp"
#include "internal.hpp"

#include <immintrin.h>

namespace tiger::detail {
namespace {

__m256i unpack_nibbles(const std::uint8_t* packed) noexcept {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(packed));
    const auto mask = _mm_set1_epi8(15);
    const auto low = _mm_and_si128(bytes, mask);
    const auto high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
}

int sum_lanes(__m256i v) noexcept {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
}

__m256i activation_codes(const ActivationBlock& activation) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(activation.codes.data()));
}

double scaled(int unsigned_dot, std::uint16_t bits, const ActivationBlock& a) noexcept {
    return (static_cast<double>(_cvtsh_ss(bits)) * a.scale) * (unsigned_dot - a.correction);
}

bool row_vnni(const std::uint8_t* packed, std::span<const ActivationBlock> input, float& output) noexcept {
    std::size_t b = 0;
    double sum = 0;
    for (; b + 1 < input.size(); b += 2, packed += 2 * Q4Block::bytes) {
        const auto bits0 = scale_bits(packed), bits1 = scale_bits(packed + Q4Block::bytes);
        if (!finite_scale(bits0) || !finite_scale(bits1)) {
            return false;
        }
        const auto w = _mm512_inserti64x4(_mm512_castsi256_si512(unpack_nibbles(packed + 2)),
                                         unpack_nibbles(packed + Q4Block::bytes + 2), 1);
        const auto a = _mm512_inserti64x4(_mm512_castsi256_si512(activation_codes(input[b])),
                                         activation_codes(input[b + 1]), 1);
        const auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, a);
        sum += scaled(sum_lanes(_mm512_castsi512_si256(dot)), bits0, input[b]);
        sum += scaled(sum_lanes(_mm512_extracti64x4_epi64(dot, 1)), bits1, input[b + 1]);
    }
    if (b < input.size()) {
        const auto bits = scale_bits(packed);
        if (!finite_scale(bits)) {
            return false;
        }
        const auto dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), unpack_nibbles(packed + 2),
                                           activation_codes(input[b]));
        sum += scaled(sum_lanes(dot), bits, input[b]);
    }
    output = round_float(sum);
    return true;
}

}

void gemv_vnni_impl(Bytes weights, std::size_t stride, std::span<const ActivationBlock> input, Output output) {
    parallel_rows(output.size(), [&](std::size_t row) {
        return row_vnni(weights.data() + row * stride, input, output[row]);
    }, nullptr, true);
}

}
