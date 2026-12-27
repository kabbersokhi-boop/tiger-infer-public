#include "activation_quant.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace tiger;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

template<class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid argument");
}

void rounding() {
    Q4ActivationWorkspace scratch(64);
    std::array<float, 64> x{};
    x[0] = 254;
    x[1] = 1;
    x[2] = -1;
    x[3] = std::nextafter(1.f, 0.f);
    x[4] = std::nextafter(-1.f, 0.f);
    x[5] = -254;
    scratch.prepare(x);
    const auto blocks = scratch.blocks();
    const std::array<std::int8_t, 6> expected{127, 1, -1, 0, 0, -127};
    check(std::ranges::equal(std::span(blocks[0].codes).first(6), expected), "rounding mismatch");
    check(blocks[0].scale == 2 && blocks[0].correction == 0, "incorrect scale or correction");
    check(blocks[1].scale == 1 && blocks[1].correction == 0, "zero block scale or correction");
    check(std::ranges::all_of(blocks[1].codes, [](int code) { return code == 0; }), "zero block codes");

    x[0] = std::numeric_limits<float>::denorm_min();
    x[1] = -x[0];
    std::fill(x.begin() + 2, x.end(), 0);
    scratch.prepare(x);
    check(scratch.blocks()[0].scale > 0 && scratch.blocks()[0].codes[0] == 127 &&
          scratch.blocks()[0].codes[1] == -127, "subnormal activation lost");
    x[0] = std::numeric_limits<float>::max();
    scratch.prepare(x);
    check(std::isfinite(scratch.blocks()[0].scale) && scratch.blocks()[0].codes[0] == 127,
          "extreme activation overflow");
    std::array<std::uint8_t, 36> w{};
    w[0] = 0xff;
    w[1] = 0x7b; // 65504, multiplied by decoded weight -8.
    std::array<float, 1> y{};
    for (const auto kernel : {Int8Dot::scalar, Int8Dot::vnni}) {
        scratch.gemv(w, y, kernel);
        check(y[0] == -std::numeric_limits<float>::infinity(), "incorrect FP32 overflow result");
    }
}

void vnni() {
    // Three blocks exercise the packed two-block ZMM iteration and the YMM tail.
    constexpr std::size_t columns = 96, rows = 5;
    constexpr auto bytes = rows * columns / 32 * 18;
    const long page = sysconf(_SC_PAGESIZE);
    check(page > 0 && bytes < static_cast<std::size_t>(page), "bad test page geometry");
    void* region = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(region != MAP_FAILED, "test mmap failed");
    struct Mapping {
        void* ptr;
        std::size_t size;
        ~Mapping() { munmap(ptr, size); }
    } mapping{region, static_cast<std::size_t>(2 * page)};
    auto* end = static_cast<std::uint8_t*>(region) + page;
    check(mprotect(end, page, PROT_NONE) == 0, "guard page setup failed");
    auto* w = end - bytes;
    std::array<float, columns> x{};
    for (std::size_t i = 0; i < columns; ++i) x[i] = static_cast<int>(i * 17 % 255) - 127;
    for (std::size_t b = 0; b < columns / 32; ++b) x[b * 32] = 127;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < columns / 32; ++b) {
            auto* block = w + (3 * r + b) * 18;
            block[0] = 0;
            // Isolate each pair half and tail. Last rows use all blocks and a negative scale.
            block[1] = (r == b || r >= 3) ? (r == 4 ? 0xbc : 0x3c) : 0;
            for (std::size_t i = 0; i < 16; ++i) {
                block[i + 2] = static_cast<std::uint8_t>((i + b) % 16 | ((15 + r - i) % 16) << 4);
            }
        }
    }
    Q4ActivationWorkspace scratch(columns);
    scratch.prepare(x);
    std::array<float, rows> expected{}, scalar{}, actual{};
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < columns / 32; ++b) {
            if (r < 3 && r != b) continue;
            for (std::size_t i = 0; i < 32; ++i) {
                const int q = (i < 16 ? (i + b) % 16 : (15 + r - (i - 16)) % 16);
                expected[r] += (q - 8) * x[b * 32 + i] * (r == 4 ? -1 : 1);
            }
        }
    }
    scratch.gemv({w, bytes}, scalar, Int8Dot::scalar);
    scratch.gemv({w, bytes}, actual, Int8Dot::vnni);
    check(expected == scalar && expected == actual, "independent integer result mismatch");
}

void invalid() {
    Q4ActivationWorkspace scratch(32);
    std::array<float, 32> x{};
    std::array<std::uint8_t, 18> w{};
    std::array<float, 1> y{};
    rejects([&] { scratch.gemv(w, y, Int8Dot::scalar); });
    rejects([&] { scratch.prepare(std::span(x).first(31)); });
    x[0] = std::numeric_limits<float>::infinity();
    rejects([&] { scratch.prepare(x); });
    check(scratch.blocks().empty(), "failed quantization remained prepared");
    x[0] = 0;
    scratch.prepare(x);
    rejects([&] { scratch.gemv(std::span(w).first(17), y, Int8Dot::vnni); });
    w[1] = 0x7c;
    rejects([&] { scratch.gemv(w, y, Int8Dot::scalar); });
    rejects([&] { scratch.gemv(w, y, Int8Dot::vnni); });

    check(std::fesetround(FE_DOWNWARD) == 0, "cannot change test rounding mode");
    rejects([&] { scratch.prepare(x); });
    check(std::fesetround(FE_TONEAREST) == 0, "cannot restore test rounding mode");
}
}

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected one test case");
        const std::string_view key(argv[1]);
        if (key == "rounding") rounding();
        else if (key == "vnni") vnni();
        else if (key == "invalid") invalid();
        else throw std::invalid_argument("unknown test case");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
