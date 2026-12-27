#pragma once

#include "tensor.hpp"

namespace tiger {

inline constexpr std::size_t max_batch = 8;

// Output is a token-major strided rectangle. Stride permits row tiling
// without an intermediate buffer. x has batch * width contiguous values.
void batch_product(TensorType type, Bytes packed, std::size_t width, std::size_t rows,
                   std::size_t batch, Input x, Output y, std::size_t y_stride, Kernel kernel);

namespace detail {
void batch_avx2(TensorType, Bytes, std::size_t, std::size_t, std::size_t, Input, Output, std::size_t);
void batch_avx512(TensorType, Bytes, std::size_t, std::size_t, std::size_t, Input, Output, std::size_t);
}

}
