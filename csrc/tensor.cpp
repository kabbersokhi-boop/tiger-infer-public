#include "batch.hpp"
#include "gguf_reader.hpp"
#include "internal.hpp"
#include "work_guard.hpp"

#include <algorithm>
#include <bit>

namespace tiger {
namespace detail {
void head_avx2(TensorType, Bytes, std::size_t, Input, Output);
void head_avx512(TensorType, Bytes, std::size_t, Input, Output);
}
namespace {

using gguf_detail::load_le;

float binary32(const std::uint8_t* data) noexcept {
    return std::bit_cast<float>(load_le<std::uint32_t>(data));
}

float binary16(const std::uint8_t* data) noexcept {
    const auto bits = load_le<std::uint16_t>(data);
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    const float magnitude = exponent
        ? std::bit_cast<float>(static_cast<std::uint32_t>((exponent + 112) << 23 | fraction << 13))
        : std::ldexp(static_cast<float>(fraction), -24);
    return bits & 0x8000u ? -magnitude : magnitude;
}

int signed_byte(std::uint8_t value) noexcept {
    return std::bit_cast<std::int8_t>(value);
}

template <TensorType Type, typename Visit>
void visit_row(Bytes data, Visit visit) {
    if constexpr (Type == TensorType::f32) {
        for (std::size_t i = 0; i < data.size(); i += 4) {
            visit(binary32(data.data() + i));
        }
    } else if constexpr (Type == TensorType::q4_0) {
        for (std::size_t i = 0; i < data.size(); i += Q4Block::bytes) {
            for (const float value : decode_q4_0(data.subspan(i).first<Q4Block::bytes>())) {
                visit(value);
            }
        }
    } else if constexpr (Type == TensorType::q8_0) {
        for (std::size_t i = 0; i < data.size(); i += 34) {
            const auto* block = data.data() + i;
            const auto scale = binary16(block);
            for (std::size_t j = 0; j < 32; ++j) {
                visit(scale * signed_byte(block[2 + j]));
            }
        }
    } else {
        static_assert(Type == TensorType::q6_k);
        for (std::size_t i = 0; i < data.size(); i += 210) {
            const auto block = data.subspan(i, 210);
            const auto scale = binary16(block.data() + 208);
            for (std::size_t j = 0; j < 256; ++j) {
                const auto half = j / 128;
                const auto group = (j % 128) / 32;
                const auto lane = j % 32;
                const auto low = (block[64 * half + 32 * (group % 2) + lane] >> (4 * (group / 2))) & 15;
                const auto high = (block[128 + 32 * half + lane] >> (2 * group)) & 3;
                const int quant = (low | (high << 4)) - 32;
                visit(scale * (signed_byte(block[192 + j / 16]) * quant));
            }
        }
    }
}

template <typename Visit>
void visit_row(TensorType type, Bytes data, Visit visit) {
    switch (type) {
        case TensorType::f32: return visit_row<TensorType::f32>(data, visit);
        case TensorType::q4_0: return visit_row<TensorType::q4_0>(data, visit);
        case TensorType::q8_0: return visit_row<TensorType::q8_0>(data, visit);
        case TensorType::q6_k: return visit_row<TensorType::q6_k>(data, visit);
    }
    throw std::invalid_argument("unsupported GGUF tensor type");
}

}

TensorLayout tensor_layout(TensorType type) {
    switch (type) {
        case TensorType::f32: return {1, 4, "F32"};
        case TensorType::q4_0: return {32, 18, "Q4_0"};
        case TensorType::q8_0: return {32, 34, "Q8_0"};
        case TensorType::q6_k: return {256, 210, "Q6_K"};
    }
    throw std::invalid_argument("unsupported GGUF tensor type");
}

Bytes TensorView::bytes() const noexcept {
    return file_->bytes().subspan(info_.absolute_offset, info_.bytes);
}

void TensorView::read_row(std::size_t row, Output output) const {
    if (row >= info_.rows || output.size() != info_.dimensions[0]) {
        throw std::invalid_argument("incorrect tensor row index or output length");
    }
    detail::disallow_overlap(bytes().data(), info_.bytes, output.data(), output.size_bytes());
    auto out = output.begin();
    visit_row(info_.type, bytes().subspan(row * info_.row_bytes, info_.row_bytes),
              [&](float value) { *out++ = value; });
}

void TensorView::gemv(Input x, Output y, Kernel kernel) const {
    if (y.size() != info_.rows) {
        throw std::invalid_argument("incorrect tensor GEMV output length");
    }
    gemv_rows(0, x, y, kernel);
}

void TensorView::gemv_rows(std::size_t first, Input x, Output y, Kernel kernel) const {
    if (info_.rank != 2 || y.empty() || first >= info_.rows || y.size() > info_.rows - first ||
        x.size() != info_.dimensions[0]) {
        throw std::invalid_argument("incorrect tensor GEMV dimensions or row range");
    }
    detail::disallow_overlap(bytes().data(), info_.bytes, y.data(), y.size_bytes());
    const auto selected = bytes().subspan(first * info_.row_bytes, y.size() * info_.row_bytes);
    if (info_.type == TensorType::q4_0) {
        switch (kernel) {
            case Kernel::scalar: return gemv_scalar(selected, y.size(), x.size(), x, y);
            case Kernel::avx2: return gemv_avx2(selected, y.size(), x.size(), x, y);
            case Kernel::avx512: return gemv_avx512(selected, y.size(), x.size(), x, y);
        }
    }
    if (info_.type == TensorType::q8_0 || info_.type == TensorType::q6_k) {
        return head_gemv(info_.type, selected, x, y, kernel);
    }
    if (kernel != Kernel::scalar) {
        throw std::invalid_argument("selected format has only a scalar GEMV path");
    }
    detail::disallow_overlap(x.data(), x.size_bytes(), y.data(), y.size_bytes());
    if (!std::all_of(x.begin(), x.end(), [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("GEMV activations must be finite");
    }
    for (std::size_t row = 0; row < y.size(); ++row) {
        double sum = 0;
        std::size_t index = 0;
        visit_row(info_.type, selected.subspan(row * info_.row_bytes, info_.row_bytes),
                  [&](float value) { sum += static_cast<double>(value) * x[index++]; });
        y[row] = detail::round_float(sum);
    }
}

void head_gemv(TensorType type, Bytes weights, Input x, Output y, Kernel kernel) {
    using gguf_detail::multiply;
    if (type != TensorType::q6_k && type != TensorType::q8_0) {
        throw std::invalid_argument("unsupported packed output-head format");
    }
    const auto layout = tensor_layout(type);
    if (x.empty() || y.empty() || x.size() % layout.block_elements) {
        throw std::invalid_argument("invalid output-head shape");
    }
    const auto stride = multiply(x.size() / layout.block_elements, layout.block_bytes);
    if (weights.size() != multiply(stride, y.size())) {
        throw std::invalid_argument("invalid output-head byte count");
    }
    detail::disallow_overlap(weights.data(), weights.size(), y.data(), y.size_bytes());
    detail::disallow_overlap(x.data(), x.size_bytes(), y.data(), y.size_bytes());
    double max_x = 0;
    for (const float value : x) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("output-head inputs must be finite");
        }
        max_x = std::max(max_x, std::abs(static_cast<double>(value)));
    }
    const double max_weight = type == TensorType::q6_k ? 65504.0 * 128 * 32 : 65504.0 * 128;
#ifdef TIGER_PORTABLE
    if (kernel == Kernel::avx2) detail::require_avx2();
    if (kernel == Kernel::avx512) detail::require_avx512();
#endif
    if (kernel != Kernel::scalar && max_x * max_weight * x.size() < std::numeric_limits<float>::max() / 2.0) {
        (kernel == Kernel::avx2 ? detail::require_avx2 : detail::require_avx512)();
        return (kernel == Kernel::avx2 ? detail::head_avx2 : detail::head_avx512)(type, weights, stride, x, y);
    }
    const auto row = [&](std::size_t r) {
        const auto data = weights.subspan(r * stride, stride);
        const auto scale_offset = type == TensorType::q6_k ? 208 : 0;
        for (std::size_t i = 0; i < stride; i += layout.block_bytes) {
            if (!finite_scale(scale_bits(data.data() + i + scale_offset))) {
                return false;
            }
        }
        double sum = 0;
        std::size_t index = 0;
        visit_row(type, data, [&](float value) { sum += static_cast<double>(value) * x[index++]; });
        y[r] = detail::round_float(sum);
        return true;
    };
    if (kernel != Kernel::scalar) {
        return detail::parallel_rows(y.size(), row);
    }
    for (std::size_t r = 0; r < y.size(); ++r) {
        if (!row(r)) {
            throw std::invalid_argument("output-head scale must be finite");
        }
    }
}

void TensorView::batch_rows(std::size_t first, std::size_t rows, std::size_t count,
                            Input x, Output y, std::size_t y_stride, Kernel kernel) const {
    if (info_.rank != 2 || first > info_.rows || rows > info_.rows - first) {
        throw std::invalid_argument("invalid batch tensor row range");
    }
    detail::disallow_overlap(bytes().data(), info_.bytes, y.data(), y.size_bytes());
    const auto data = bytes().subspan(first * info_.row_bytes, rows * info_.row_bytes);
    batch_product(info_.type, data, info_.dimensions[0], rows, count, x, y, y_stride, kernel);
}

void batch_product(TensorType type, Bytes packed, std::size_t width, std::size_t rows,
                   std::size_t batch, Input x, Output y, std::size_t y_stride, Kernel kernel) {
    using gguf_detail::add;
    using gguf_detail::multiply;
    const auto layout = tensor_layout(type);
    if (!batch || batch > max_batch || !width || width % layout.block_elements || !rows || y_stride < rows) {
        throw std::invalid_argument("invalid matrix batch geometry");
    }
    const auto row_bytes = multiply(width / layout.block_elements, layout.block_bytes);
    if (x.size() != multiply(width, batch) || y.size() < add(multiply(batch - 1, y_stride), rows) ||
        packed.size() != multiply(row_bytes, rows)) {
        throw std::invalid_argument("incorrect batch buffer extent");
    }
    detail::disallow_overlap(x.data(), x.size_bytes(), y.data(), y.size_bytes());
    detail::disallow_overlap(packed.data(), packed.size_bytes(), y.data(), y.size_bytes());
    const auto single = [&](std::size_t t) {
        const auto input = x.subspan(t * width, width);
        const auto out = y.subspan(t * y_stride, rows);
        if (type == TensorType::q4_0) {
            const auto fn = kernel == Kernel::avx2 ? gemv_avx2 : kernel == Kernel::avx512 ? gemv_avx512
                                                                                       : gemv_scalar;
            return fn(packed, rows, width, input, out);
        }
        return head_gemv(type, packed, input, out, kernel);
    };
    if (batch == 1 && type != TensorType::f32) {
        return single(0);
    }

    const double max_weight = type == TensorType::q4_0 ? 65504.0 * 8 :
        type == TensorType::q8_0 ? 65504.0 * 128 : 65504.0 * 128 * 32;
    bool wide = false;
    for (std::size_t t = 0; t < batch; ++t) {
        double max_x = 0;
        for (const auto value : x.subspan(t * width, width)) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("batch inputs must be finite");
            }
            max_x = std::max(max_x, std::abs(static_cast<double>(value)));
        }
        const double bound = max_x * max_weight * static_cast<double>(width);
        const double limit = std::numeric_limits<float>::max() / 2.0;
        wide |= type == TensorType::q4_0 ? bound > limit : bound >= limit;
    }
    const bool simd = type != TensorType::f32 && kernel != Kernel::scalar;
    if (simd && wide) {
        // A wide input must not change the arithmetic of its other tokens.
        for (std::size_t t = 0; t < batch; ++t) {
            single(t);
        }
        return;
    }
    if (simd) {
        (kernel == Kernel::avx2 ? detail::require_avx2 : detail::require_avx512)();
        const auto fn = kernel == Kernel::avx2 ? detail::batch_avx2 : detail::batch_avx512;
        return fn(type, packed, width, rows, batch, x, y, y_stride);
    }
    const auto scalar = [&](std::size_t row) {
        const auto data = packed.subspan(row * row_bytes, row_bytes);
        if (type != TensorType::f32) {
            const std::size_t offset = type == TensorType::q6_k ? 208 : 0;
            for (std::size_t i = offset; i < row_bytes; i += layout.block_bytes) {
                if (!finite_scale(scale_bits(data.data() + i))) {
                    return false;
                }
            }
        }
        double accum[max_batch]{};
        std::size_t column = 0;
        bool finite = true;
        visit_row(type, data, [&](float weight) {
            finite &= std::isfinite(weight);
            for (std::size_t t = 0; t < batch; ++t) {
                accum[t] += static_cast<double>(weight) * x[t * width + column];
            }
            ++column;
        });
        if (finite) {
            for (std::size_t t = 0; t < batch; ++t) {
                y[t * y_stride + row] = detail::round_float(accum[t]);
            }
        }
        return finite;
    };
    for (std::size_t row = 0; row < rows; ++row) {
        if (!scalar(row)) {
            throw std::invalid_argument("batch weights and block scales must be finite");
        }
    }
}

void validate_tensor_values(const TensorView& tensor, WorkGuard* guard) {
    const auto data = tensor.bytes();
    const auto type = tensor.info().type;
    const auto stride = tensor_layout(type).block_bytes;
    const auto scale_offset = type == TensorType::q6_k ? 208u : 0u;
    constexpr std::size_t slice = 65536;
    std::size_t next_check = 0;
    for (std::size_t i = 0; i < data.size(); i += stride) {
        if (guard && i >= next_check) {
            guard->check();
            next_check = i + slice * stride;
        }
        const bool valid = type == TensorType::f32 ? std::isfinite(binary32(data.data() + i))
            : finite_scale(load_le<std::uint16_t>(data.data() + i + scale_offset));
        if (!valid) {
            throw std::invalid_argument("nonfinite GGUF weights or block scale in " +
                                        std::string(tensor.info().name));
        }
    }
}

}
