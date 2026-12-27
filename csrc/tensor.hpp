#pragma once

#include "mapped_file.hpp"

#include <array>
#include <memory>
#include <string_view>

namespace tiger {

enum class TensorType : std::uint32_t { f32 = 0, q4_0 = 2, q8_0 = 8, q6_k = 14 };
enum class Kernel { scalar, avx2, avx512 };

struct TensorLayout {
    std::size_t block_elements;
    std::size_t block_bytes;
    std::string_view name;
};
TensorLayout tensor_layout(TensorType type);

struct TensorInfo {
    std::string_view name;
    TensorType type;
    std::array<std::size_t, 4> dimensions;
    std::size_t rank;
    std::size_t row_bytes;
    std::size_t rows;
    std::size_t bytes;
    std::size_t relative_offset;
    std::size_t absolute_offset;
};

class TensorView {
public:
    const TensorInfo& info() const noexcept { return info_; }
    Bytes bytes() const noexcept;
    void read_row(std::size_t row, Output output) const;
    void gemv(Input activations, Output output, Kernel kernel) const;
    void batch_rows(std::size_t first, std::size_t rows, std::size_t count,
                    Input x, Output y, std::size_t y_stride, Kernel kernel) const;
    void gemv_rows(std::size_t first, Input activations, Output output, Kernel kernel) const;

private:
    friend class GGUFModel;
    TensorView(TensorInfo info, std::shared_ptr<const MappedFile> file)
        : info_(info), file_(std::move(file)) {}
    TensorInfo info_;
    std::shared_ptr<const MappedFile> file_;
};

void head_gemv(TensorType type, Bytes weights, Input x, Output y, Kernel kernel);

class WorkGuard;
void validate_tensor_values(const TensorView& tensor, WorkGuard* guard = nullptr);

}
