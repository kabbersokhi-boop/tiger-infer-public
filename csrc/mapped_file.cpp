#include "mapped_file.hpp"
#include "inference_error.hpp"

#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tiger {
namespace {

class Descriptor {
public:
    explicit Descriptor(int fd) : fd_(fd) {
        if (fd < 0) {
            throw std::system_error(errno, std::generic_category(), "open GGUF file");
        }
    }
    ~Descriptor() { close(fd_); }
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    int get() const noexcept { return fd_; }

private:
    int fd_;
};

struct LiveMappings {
    std::mutex mutex;
    std::set<const MappedFile*> files;
    std::size_t reserved{};
};

LiveMappings& live_mappings() {
    static LiveMappings mappings;
    return mappings;
}

std::size_t kib_field(const std::string& line) {
    const auto separator = line.find(':');
    return std::stoull(line.substr(separator + 1)) * 1024;
}

}

ProcessMemory process_memory() {
    std::ifstream status("/proc/self/status");
    if (!status) {
        throw std::runtime_error("cannot read process memory statistics");
    }
    ProcessMemory result;
    std::string line;
    while (std::getline(status, line)) {
        if (line.starts_with("VmRSS:")) {
            result.rss = kib_field(line);
        } else if (line.starts_with("VmHWM:")) {
            result.peak_rss = kib_field(line);
        } else if (line.starts_with("RssAnon:")) {
            result.anonymous = kib_field(line);
        } else if (line.starts_with("RssFile:")) {
            result.file_backed = kib_field(line);
        } else if (line.starts_with("VmSwap:")) {
            result.swap = kib_field(line);
        }
    }
    return result;
}

namespace {

void admit_locked(std::size_t bytes, const LiveMappings& mappings) {
    constexpr std::size_t host_reserve = 512 * 1024 * 1024;
    const auto process = process_memory();
    if (bytes >= engine_ceiling || mappings.reserved >= engine_ceiling - bytes) {
        throw MemoryAbort("native reservations meet or exceed the resident ceiling");
    }
    // Charge native reservations in full even when their pages already contribute to RSS.
    bytes += mappings.reserved;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    std::size_t available = 0;
    while (std::getline(meminfo, line)) {
        if (line.starts_with("MemAvailable:")) {
            available = kib_field(line);
            break;
        }
    }
    // Charge the unfaulted part of every active mapping once. RSS already
    // accounts for mapped resident pages and for other process allocations.
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        throw std::runtime_error("cannot determine mapping page size");
    }
    const auto page = static_cast<std::size_t>(page_size);
    for (const auto* mapping : mappings.files) {
        const auto mapped = (mapping->bytes().size() + page - 1) / page * page;
        const auto resident = mapping->resident_bytes();
        const auto missing = resident < mapped ? mapped - resident : 0;
        if (missing >= engine_ceiling || bytes >= engine_ceiling - missing) {
            throw MemoryAbort("live GGUF mapping reservations exceed the resident ceiling");
        }
        bytes += missing;
    }
    if (bytes >= engine_ceiling || process.rss >= engine_ceiling - bytes ||
        process.swap || available < host_reserve || bytes > available - host_reserve) {
        throw MemoryAbort("model memory admission failed (RSS=" + std::to_string(process.rss) +
                                 ", swap=" + std::to_string(process.swap) + ", available=" +
                                 std::to_string(available) + ", extra=" + std::to_string(bytes) + ")");
    }
}

}

void admit_memory(std::size_t bytes) {
    auto& mappings = live_mappings();
    const std::lock_guard guard(mappings.mutex);
    admit_locked(bytes, mappings);
}

MemoryReservation::MemoryReservation(std::size_t bytes) : bytes_(bytes) {
    auto& mappings = live_mappings();
    const std::lock_guard guard(mappings.mutex);
    admit_locked(bytes, mappings);
    mappings.reserved += bytes;
}

MemoryReservation::~MemoryReservation() {
    auto& mappings = live_mappings();
    const std::lock_guard guard(mappings.mutex);
    mappings.reserved -= bytes_;
}

MappedFile::MappedFile(const std::filesystem::path& path) {
    // Nonblocking open lets fstat reject FIFO inputs without waiting for a peer.
    const Descriptor fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY));
    struct stat info{};
    if (fstat(fd.get(), &info) != 0) {
        throw std::system_error(errno, std::generic_category(), "fstat GGUF file");
    }
    if (!S_ISREG(info.st_mode) || info.st_size < 24 ||
        static_cast<std::uintmax_t>(info.st_size) > engine_ceiling) {
        throw std::invalid_argument("GGUF requires a regular, nonempty file within the size limit");
    }
    bytes_ = static_cast<std::size_t>(info.st_size);
    // Reserve the worst-case resident file size and the bounded parser index.
    auto& mappings = live_mappings();
    const std::lock_guard guard(mappings.mutex);
    admit_locked(bytes_ + 4 * 1024 * 1024, mappings);
    const auto start = std::chrono::steady_clock::now();
    void* const mapping = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd.get(), 0);
    if (mapping == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap GGUF file");
    }
    mapping_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    data_ = static_cast<const std::uint8_t*>(mapping);
    try {
        mappings.files.insert(this);
    } catch (...) {
        munmap(mapping, bytes_);
        throw;
    }
}

MappedFile::~MappedFile() {
    auto& mappings = live_mappings();
    const std::lock_guard guard(mappings.mutex);
    mappings.files.erase(this);
    munmap(const_cast<std::uint8_t*>(data_), bytes_);
}

std::size_t MappedFile::resident_bytes() const {
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool in_region = false;
    const auto wanted = reinterpret_cast<std::uintptr_t>(data_);
    while (std::getline(smaps, line)) {
        if (in_region && line.starts_with("Rss:")) {
            return kib_field(line);
        }
        const auto separator = line.find('-');
        if (separator != std::string::npos && separator < line.find(' ')) {
            std::uintptr_t start{};
            std::istringstream region(line);
            if (region >> std::hex >> start) {
                in_region = start == wanted;
            }
        }
    }
    throw std::runtime_error("GGUF mapping RSS unavailable in smaps");
}

}
