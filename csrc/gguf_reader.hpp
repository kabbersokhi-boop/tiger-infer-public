#pragma once

#include "kernels.hpp"

#include <bit>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace tiger::gguf_detail {

inline std::size_t add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::overflow_error("GGUF size addition overflow");
    }
    return a + b;
}

inline std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("GGUF size multiplication overflow");
    }
    return a * b;
}

template <typename U>
U load_le(const std::uint8_t* bytes) noexcept {
    static_assert(std::is_unsigned_v<U>);
    U value = 0;
    for (std::size_t index = 0; index < sizeof(U); ++index) {
        value |= static_cast<U>(static_cast<std::uint64_t>(bytes[index]) << (8 * index));
    }
    return value;
}

class Reader {
public:
    explicit Reader(Bytes bytes) : bytes_(bytes) {}
    std::size_t position() const noexcept { return position_; }
    std::size_t remaining() const noexcept { return bytes_.size() - position_; }

    Bytes take(std::size_t count) {
        if (count > remaining()) {
            throw std::invalid_argument("truncated GGUF");
        }
        const auto value = bytes_.subspan(position_, count);
        position_ += count;
        return value;
    }

    template <typename U>
    U read() { return load_le<U>(take(sizeof(U)).data()); }

    std::string_view string(std::size_t limit = 1024 * 1024) {
        const auto length = read<std::uint64_t>();
        if (length > limit) {
            throw std::invalid_argument("GGUF string exceeds its size limit");
        }
        const auto data = take(length);
        for (std::size_t i = 0; i < data.size();) {
            const auto lead = data[i++];
            if (lead < 0x80) {
                continue;
            }
            const unsigned tail = lead < 0xe0 ? 1 : (lead < 0xf0 ? 2 : 3);
            if (lead < 0xc2 || lead > 0xf4 || data.size() - i < tail ||
                (lead == 0xe0 && data[i] < 0xa0) || (lead == 0xed && data[i] >= 0xa0) ||
                (lead == 0xf0 && data[i] < 0x90) || (lead == 0xf4 && data[i] >= 0x90)) {
                throw std::invalid_argument("invalid UTF-8 in GGUF string");
            }
            for (unsigned j = 0; j < tail; ++j) {
                if ((data[i++] & 0xc0) != 0x80) {
                    throw std::invalid_argument("invalid UTF-8 in GGUF string");
                }
            }
        }
        return {reinterpret_cast<const char*>(data.data()), data.size()};
    }

private:
    Bytes bytes_;
    std::size_t position_{};
};

}
