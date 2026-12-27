#pragma once

#include "kernels.hpp"
#include "q4_0.hpp"

#include <cmath>
#include <cfenv>
#include <limits>
#include <omp.h>
#include <sched.h>
#include <stdexcept>
#include <xmmintrin.h>

namespace tiger::detail {

void require_tigerlake();
void require_avx2();
void require_avx512();
const std::array<int, 4>& omp_cpus();
void disallow_overlap(const void* input, std::size_t input_bytes,
                      const void* output, std::size_t output_bytes);
bool validate_gemv(Bytes weights, std::size_t rows, std::size_t columns, Input x, Output y);
void validate_elementwise(Input x, Input weights, Output y);
void validate_rmsnorm(Input x, Input weights, double epsilon, Output y);
float round_float(double value) noexcept;
bool gemv_scalar_row(const std::uint8_t* weights, Input x, float& output) noexcept;

inline bool canonical_fp_environment() noexcept {
    return std::fegetround() == FE_TONEAREST && (_mm_getcsr() & 0xe040u) == 0;
}

template <typename Row>
void parallel_rows(std::size_t rows, Row compute, std::array<int, 4>* cpus = nullptr,
                   bool canonical_arithmetic = false) {
    const auto& expected = omp_cpus();
    unsigned observed = 0;
    int placement_error = 0;
    int invalid_scale = 0;
    int arithmetic_error = 0;
    #pragma omp parallel num_threads(4) proc_bind(close) reduction(|: observed, placement_error, invalid_scale, arithmetic_error)
    {
        const bool bad_fp = canonical_arithmetic && !canonical_fp_environment();
        arithmetic_error |= bad_fp;
        const int place = omp_get_place_num();
        const int cpu = sched_getcpu();
        if (omp_get_num_threads() != 4 || omp_get_dynamic() || place < 0 || place >= 4 ||
            expected[place] != cpu) {
            placement_error = 1;
        } else {
            observed |= 1u << static_cast<unsigned>(place);
            if (cpus) {
                (*cpus)[omp_get_thread_num()] = cpu;
            }
        }
        #pragma omp for schedule(static)
        for (std::size_t row = 0; row < rows; ++row) {
            if (!bad_fp) {
                invalid_scale |= !compute(row);
            }
        }
    }
    if (placement_error || observed != 15) {
        throw std::runtime_error("OpenMP team did not occupy all four configured physical cores");
    }
    if (arithmetic_error) {
        throw std::invalid_argument("INT8 projection requires canonical OpenMP arithmetic");
    }
    if (invalid_scale) {
        throw std::invalid_argument("Q4_0 scale must be finite");
    }
}

}
