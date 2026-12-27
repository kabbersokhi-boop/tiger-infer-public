#pragma once

#include "kernels.hpp"

#include <filesystem>

namespace tiger {

constexpr std::size_t engine_ceiling = 2'000'000'000;

struct ProcessMemory {
    std::size_t rss{};
    std::size_t peak_rss{};
    std::size_t anonymous{};
    std::size_t file_backed{};
    std::size_t swap{};
};

ProcessMemory process_memory();
void admit_memory(std::size_t bytes);

class MemoryReservation {
public:
    explicit MemoryReservation(std::size_t bytes);
    ~MemoryReservation();
    MemoryReservation(const MemoryReservation&) = delete;
    MemoryReservation& operator=(const MemoryReservation&) = delete;
    std::size_t bytes() const noexcept { return bytes_; }

private:
    std::size_t bytes_;
};

class MappedFile final {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    Bytes bytes() const noexcept { return {data_, bytes_}; }
    std::size_t resident_bytes() const;
    double mapping_ms() const noexcept { return mapping_ms_; }

private:
    const std::uint8_t* data_{};
    std::size_t bytes_{};
    double mapping_ms_{};
};

}
