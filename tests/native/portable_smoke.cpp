#include "activation_quant.hpp"
#include "kernels.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    std::array<std::uint8_t, 18> weights{};
    weights[1] = 0x3c;  // binary16 1.0
    std::array<float, 32> input{};
    input.fill(1.0f);
    std::array<float, 1> output{};
    tiger::gemv_scalar(weights, 1, 32, input, output);
    if (output[0] != -256.0f) return 1;

    const auto caps = tiger::hardware();
    const bool must_reject = argc == 2 && std::string_view(argv[1]) == "--expect-no-simd";
    if (must_reject && (caps.avx2 || caps.avx512 || caps.vnni)) return 2;
    const auto reject = [](auto operation) {
        try {
            operation();
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    if (!caps.avx2 && !reject([&] { tiger::gemv_avx2(weights, 1, 32, input, output); })) return 3;
    if (!caps.avx512 && !reject([&] { tiger::gemv_avx512(weights, 1, 32, input, output); })) return 4;
    tiger::Q4ActivationWorkspace quantized(input.size());
    quantized.prepare(input);
    if (!caps.vnni && !reject([&] { quantized.gemv(weights, output, tiger::Int8Dot::vnni); })) return 5;
    std::cout << "scalar result and unavailable SIMD policy checks passed\n";
}
