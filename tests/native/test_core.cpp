#include "kernels.hpp"
#include "q4_0.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::array<tiger::Gemv, 3> paths{tiger::gemv_scalar, tiger::gemv_avx2, tiger::gemv_avx512};

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception = std::invalid_argument, typename Function>
void rejects(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

void format() {
    std::array<std::uint8_t, 18> block{0, 0x3c};
    for (unsigned j = 0; j < 16; ++j) {
        block[j + 2] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
    }
    auto decoded = tiger::decode_q4_0(block);
    for (int j = 0; j < 16; ++j) {
        check(decoded[j] == j - 8 && decoded[j + 16] == 7 - j, "nibble order or centering");
    }
    block[1] = 0xbc;
    check(tiger::decode_q4_0(block)[0] == 8, "negative scale");
    block[1] = 0x80;
    check(std::signbit(tiger::decode_q4_0(block)[16]), "negative zero scale");
    block[0] = 1;
    block[1] = 0;
    check(tiger::decode_q4_0(block)[0] == -0x1p-21f, "half subnormal");
    block[0] = 0xff;
    block[1] = 0x7b;
    check(tiger::decode_q4_0(block)[0] == -524032, "max half");
    block[1] = 0x7e;
    rejects([&] { tiger::decode_q4_0(block); });
}

void gemv() {
    constexpr std::size_t rows = 5;
    constexpr std::size_t columns = 96;
    std::array<std::uint8_t, rows * 54 + 1> backing{};
    const std::span packed(backing.data() + 1, backing.size() - 1);
    for (std::size_t i = 0; i < rows * 3; ++i) {
        packed[18 * i + 1] = i % 2 == 0 ? 0x3c : 0xbc;
        std::fill_n(packed.data() + 18 * i + 2, 16, 0xa9);
    }
    std::array<float, columns> x;
    for (std::size_t i = 0; i < columns; ++i) {
        x[i] = i % 32 < 16 ? 1.0f : 2.0f;
    }
    std::array<float, rows> out{};
    for (const auto kernel : paths) {
        kernel(packed, rows, columns, x, out);
        for (std::size_t row = 0; row < rows; ++row) {
            check(out[row] == (row % 2 == 0 ? 80.0f : -80.0f), "hand-computed GEMV");
        }
        x.fill(std::numeric_limits<float>::max());
        kernel(packed, rows, columns, x, out);
        check(std::isinf(out[0]) && out[0] > 0 && std::isinf(out[1]) && out[1] < 0,
              "wide accumulator and output overflow");
        for (std::size_t i = 0; i < columns; ++i) {
            x[i] = i % 32 < 16 ? 1.0f : 2.0f;
        }
    }
}

void validation() {
    std::array<std::uint8_t, 18> packed{};
    std::array<float, 32> x{};
    std::array<float, 1> y{};
    const auto max = std::numeric_limits<std::size_t>::max();
    rejects<std::overflow_error>([&] { tiger::packed_size(max, 32); });
    rejects<std::overflow_error>([&] { tiger::packed_size(1, max - (max % 32)); });
    rejects<std::overflow_error>([&] { tiger::packed_size(max / 32, 1024); });
    for (const auto kernel : paths) {
        rejects([&] { kernel(packed, 1, 31, x, y); });
        rejects([&] { kernel(packed, 0, 32, x, y); });
        rejects([&] { kernel(tiger::Bytes(packed).first(17), 1, 32, x, y); });
        rejects([&] { kernel(packed, 1, 32, x, {x.data() + 31, 1}); });
        x[0] = std::numeric_limits<float>::infinity();
        rejects([&] { kernel(packed, 1, 32, x, y); });
        x[0] = 0;
        for (const auto high : {0x7c, 0x7e, 0xfc}) {
            packed[1] = static_cast<std::uint8_t>(high);
            rejects([&] { kernel(packed, 1, 32, x, y); });
        }
        packed[1] = 0;
    }
}

void bounds() {
    const long page = sysconf(_SC_PAGESIZE);
    check(page >= 18, "page size");
    void* memory = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(memory != MAP_FAILED, "mmap");
    auto* boundary = static_cast<std::uint8_t*>(memory) + page;
    struct Mapping {
        void* address;
        std::size_t length;
        ~Mapping() { munmap(address, length); }
    } mapping{memory, static_cast<std::size_t>(2 * page)};
    check(mprotect(boundary, page, PROT_NONE) == 0, "mprotect");
    auto* block = boundary - 18;
    block[1] = 0x3c;
    std::array<float, 32> x;
    x.fill(1);
    std::array<float, 1> y{};
    for (const auto kernel : paths) {
        kernel({block, 18}, 1, 32, x, y);
        check(y[0] == -256, "guard-page GEMV");
    }
}

void rmsnorm() {
    for (const auto kernel : {tiger::rmsnorm_scalar, tiger::rmsnorm_avx2}) {
        std::array<float, 5> x{}, out{};
        const std::array<float, 5> w{1, -2, 3, 4, 5};
        kernel(x, w, 0.00001, out);
        check(std::all_of(out.begin(), out.end(), [](float v) { return v == 0; }), "zero RMSNorm");
        x = {1, 2, -3, 4, -5};
        kernel(x, w, 1.0, out);
        for (std::size_t i = 0; i < x.size(); ++i) {
            check(std::abs(out[i] - (x[i] * w[i] / std::sqrt(12.0))) < 1e-6, "tail RMSNorm");
        }
        rejects([&] { kernel(x, w, 0.0, out); });
        rejects([&] { kernel(x, w, 1.0, x); });
    }
}

void swiglu() {
    const std::array<float, 5> g{-1000, -1, -0.0f, 1, 1000};
    const std::array<float, 5> u{2, 2, 2, 2, 2};
    std::array<float, 5> y{};
    tiger::swiglu(g, u, y);
    check(y[0] == 0 && std::signbit(y[0]) && y[2] == 0 && std::signbit(y[2]) &&
          y[4] == 2000, "stable extreme SwiGLU");
    check(std::abs(y[1] + 0.53788284f) < 1e-7f && std::abs(y[3] - 1.46211716f) < 1e-7f,
          "SwiGLU reference values");
    rejects([&] { tiger::swiglu(g, g, {y.data(), 4}); });
}

void placement() {
    const auto hw = tiger::hardware();
    check(hw.tiger_lake && hw.tigerlake_isa && hw.avx2 && hw.avx512 && (hw.xcr0 & 0xe6) == 0xe6,
          "Tiger Lake and OS vector support");
    auto cpus = tiger::verify_openmp();
    std::sort(cpus.begin(), cpus.end());
    check(std::adjacent_find(cpus.begin(), cpus.end()) == cpus.end(), "duplicate OpenMP worker CPU");
}

}

int main(int argc, char** argv) {
    constexpr std::pair<std::string_view, void (*)()> cases[]{
        {"format", format},
        {"gemv", gemv}, {"validation", validation}, {"bounds", bounds},
        {"rmsnorm", rmsnorm}, {"swiglu", swiglu}, {"placement", placement}
    };
    try {
        if (argc == 2) {
            for (const auto& [name, test] : cases) {
                if (name == argv[1]) {
                    test();
                    return 0;
                }
            }
        }
        throw std::invalid_argument("expected a native test case name");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
