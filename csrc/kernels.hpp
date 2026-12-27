#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace tiger {

using Bytes = std::span<const std::uint8_t>;
using Input = std::span<const float>;
using Output = std::span<float>;
using Gemv = void (*)(Bytes, std::size_t, std::size_t, Input, Output);

struct Hardware {
    bool tiger_lake;
    bool avx2;
    bool avx512;
    bool vnni;
    bool tigerlake_isa;
    std::uint64_t xcr0;
};

Hardware hardware() noexcept;
std::array<int, 4> verify_openmp();
std::size_t packed_size(std::size_t rows, std::size_t columns);

void gemv_scalar(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y);
void gemv_avx2(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y);
void gemv_avx512(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y);
void rmsnorm_scalar(Input x, Input weights, double epsilon, Output y);
void rmsnorm_avx2(Input x, Input weights, double epsilon, Output y);
void swiglu(Input gate, Input up, Output y);

}
