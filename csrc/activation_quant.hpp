#pragma once

#include "mapped_file.hpp"
#include "q4_0.hpp"

#include <string_view>
#include <vector>

namespace tiger {

enum class ActivationPolicy { fp32, int8_vnni };
enum class Int8Dot { scalar, vnni };

constexpr std::string_view activation_name(ActivationPolicy policy) noexcept {
    return policy == ActivationPolicy::int8_vnni ? "int8_vnni" : "fp32";
}

struct ActivationBlock {
    std::array<std::int8_t, Q4Block::values> codes;
    double scale;
    int correction;
};

// One writer. Only prepared data owned by this workspace can reach the row kernels.
class Q4ActivationWorkspace {
public:
    explicit Q4ActivationWorkspace(std::size_t max_columns);
    void prepare(Input input);
    std::span<const ActivationBlock> blocks() const noexcept { return std::span(blocks_).first(active_); }
    std::size_t reserved_bytes() const noexcept { return reservation_.bytes(); }
    void gemv(Bytes weights, Output output, Int8Dot kernel) const;

private:
    MemoryReservation reservation_;
    std::vector<ActivationBlock> blocks_;
    std::size_t active_{};
};

namespace detail {
void require_vnni();
void gemv_vnni_impl(Bytes weights, std::size_t stride, std::span<const ActivationBlock> input, Output output);
}

}
