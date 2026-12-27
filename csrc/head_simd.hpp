#pragma once

#include "internal.hpp"
#include "tensor.hpp"

#include <immintrin.h>
#include <bit>

namespace tiger::detail {

template <int Group>
inline __m128i q6_values(const std::uint8_t* half_low, const std::uint8_t* half_high,
                        std::size_t lane) noexcept {
    const auto low = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(
        half_low + (Group % 2) * 32 + lane));
    const auto high = _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(half_high + lane));
    const auto lo = _mm_and_si128(_mm_srli_epi16(low, 4 * (Group / 2)), _mm_set1_epi8(15));
    const auto hi = _mm_and_si128(_mm_srli_epi16(high, 2 * Group), _mm_set1_epi8(3));
    return _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi, 4)), _mm_set1_epi8(32));
}

inline float signed_scale(std::uint8_t bits) noexcept {
    return static_cast<float>(std::bit_cast<std::int8_t>(bits));
}

}
