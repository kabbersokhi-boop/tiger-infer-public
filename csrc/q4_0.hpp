#pragma once

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tiger {

struct Q4Block {
    static constexpr std::size_t values = 32;
    static constexpr std::size_t bytes = 18;
    std::array<std::uint8_t, 2> scale;
    std::array<std::uint8_t, 16> quants;
};

static_assert(CHAR_BIT == 8 && sizeof(Q4Block) == Q4Block::bytes);
static_assert(alignof(Q4Block) == 1 && offsetof(Q4Block, quants) == 2);

inline std::uint16_t scale_bits(const std::uint8_t* block) noexcept {
    return static_cast<std::uint16_t>(block[0] | (static_cast<unsigned>(block[1]) << 8));
}

inline bool finite_scale(std::uint16_t bits) noexcept {
    return (bits & 0x7c00u) != 0x7c00u;
}

std::array<float, Q4Block::values> decode_q4_0(
    std::span<const std::uint8_t, Q4Block::bytes> block);

}
