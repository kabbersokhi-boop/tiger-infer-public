#include "internal.hpp"

#include <cpuid.h>
#include <fstream>
#include <set>
#include <string>
#include <utility>

namespace tiger {

Hardware hardware() noexcept {
    static const Hardware capabilities = [] {
        unsigned eax, ebx, ecx, edx;
        std::uint64_t xcr0 = 0;
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & bit_OSXSAVE)) {
            unsigned low, high;
            asm volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
            xcr0 = (static_cast<std::uint64_t>(high) << 32) | low;
        }
        const bool avx2 = (xcr0 & 0x06) == 0x06 &&
            __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
            __builtin_cpu_supports("f16c");
        const bool avx512 = avx2 && (xcr0 & 0xe6) == 0xe6 &&
            __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512cd");
        const bool vnni = avx512 && __builtin_cpu_supports("avx512vnni");
        const bool target = vnni && __builtin_cpu_supports("avx512ifma") &&
            __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vbmi2") &&
            __builtin_cpu_supports("avx512bitalg") && __builtin_cpu_supports("avx512vpopcntdq") &&
            __builtin_cpu_supports("avx512vp2intersect") && __builtin_cpu_supports("gfni") &&
            __builtin_cpu_supports("vaes") && __builtin_cpu_supports("vpclmulqdq") &&
            __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2") &&
            __builtin_cpu_supports("lzcnt") && __builtin_cpu_supports("popcnt");
        return Hardware{static_cast<bool>(__builtin_cpu_is("tigerlake")), avx2, avx512,
                        vnni, target, xcr0};
    }();
    return capabilities;
}

std::array<int, 4> verify_openmp() {
    std::array<int, 4> cpus{};
    detail::parallel_rows(0, [](std::size_t) { return true; }, &cpus);
    return cpus;
}

namespace detail {

void require_tigerlake() {
#ifndef TIGER_PORTABLE
    const auto caps = hardware();
    if (!caps.tiger_lake || !caps.tigerlake_isa) {
        throw std::runtime_error("Tiger Lake ISA and OS vector state are required for this build");
    }
#endif
}

void require_avx2() {
    require_tigerlake();
    if (!hardware().avx2) {
        throw std::runtime_error("AVX2, FMA, F16C and OS YMM state are required");
    }
}

void require_avx512() {
    require_tigerlake();
    if (!hardware().avx512) {
        throw std::runtime_error("AVX-512 and OS ZMM state are required");
    }
}

const std::array<int, 4>& omp_cpus() {
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
    static const auto cpus = [] {
        if (omp_get_num_places() != 4 || omp_get_proc_bind() == omp_proc_bind_false) {
            throw std::runtime_error("configure OMP_PLACES with four singleton CPUs and OMP_PROC_BIND=close");
        }
        std::array<int, 4> result{};
        std::set<std::pair<int, int>> cores;
        for (int place = 0; place < 4; ++place) {
            if (omp_get_place_num_procs(place) != 1) {
                throw std::runtime_error("each OpenMP place must contain one logical CPU");
            }
            omp_get_place_proc_ids(place, &result[place]);
            const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(result[place]) + "/topology/";
            int socket;
            int core;
            if (!(std::ifstream(base + "physical_package_id") >> socket) ||
                !(std::ifstream(base + "core_id") >> core) || !cores.emplace(socket, core).second) {
                throw std::runtime_error("OpenMP places must identify four distinct physical cores");
            }
        }
        return result;
    }();
    return cpus;
}

}
}
