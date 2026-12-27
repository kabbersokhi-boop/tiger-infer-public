#pragma once

#include <stdexcept>
#include <string_view>

namespace tiger {

struct Cancelled : std::runtime_error { using std::runtime_error::runtime_error; };
struct ThermalAbort : std::runtime_error { using std::runtime_error::runtime_error; };
struct MemoryAbort : std::runtime_error { using std::runtime_error::runtime_error; };
struct CacheExhausted : std::runtime_error { using std::runtime_error::runtime_error; };

inline std::string_view error_code(const std::exception& error) noexcept {
    if (dynamic_cast<const Cancelled*>(&error)) return "request_cancelled";
    if (dynamic_cast<const ThermalAbort*>(&error)) return "thermal_guard";
    if (dynamic_cast<const MemoryAbort*>(&error)) return "memory_guard";
    if (dynamic_cast<const CacheExhausted*>(&error)) return "cache_exhaustion";
    return "internal_inference";
}

}
