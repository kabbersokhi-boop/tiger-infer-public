#include "kv_arena.hpp"
#include "inference_error.hpp"
#include "gguf_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <system_error>

#include <sys/mman.h>
#include <unistd.h>

namespace tiger {
namespace {

using gguf_detail::add;
using gguf_detail::multiply;
using Clock = std::chrono::steady_clock;

std::atomic<std::size_t> pool_bytes{};
std::atomic<std::uint64_t> generation{};

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::size_t os_page_size() {
    const auto size = sysconf(_SC_PAGESIZE);
    if (size <= 0) {
        throw std::runtime_error("cannot determine KV arena mapping alignment");
    }
    return static_cast<std::size_t>(size);
}

std::size_t block_size(std::size_t tokens, std::size_t bytes, std::size_t slots) {
    if ((tokens != 8 && tokens != 16 && tokens != 32) || !bytes || bytes % sizeof(std::uint16_t) ||
        !slots || slots > 4096) {
        throw std::invalid_argument("invalid KV arena geometry");
    }
    return multiply(tokens, bytes);
}

std::size_t round_mapping(std::size_t bytes) {
    const auto page = os_page_size();
    return add(bytes, page - 1) / page * page;
}

std::uint64_t new_generation() {
    auto n = generation.load();
    do {
        if (n == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("KV page generations exhausted");
        }
    } while (!generation.compare_exchange_weak(n, n + 1));
    return n + 1;
}

}

KVArena::PoolBudget::PoolBudget(std::size_t bytes) : bytes_(bytes) {
    auto occupied = pool_bytes.load();
    do {
        if (bytes > byte_ceiling - occupied) {
            throw MemoryAbort("combined KV pools exceed the 256 MB limit");
        }
    } while (!pool_bytes.compare_exchange_weak(occupied, occupied + bytes));
}

KVArena::PoolBudget::~PoolBudget() {
    pool_bytes.fetch_sub(bytes_);
}

KVArena::KVArena(std::size_t tokens, std::size_t per_token, std::size_t slots)
    : tokens_(tokens), bytes_(block_size(tokens, per_token, slots)),
      mapped_bytes_(round_mapping(multiply(bytes_, slots))),
      metadata_bytes_(add(multiply(slots, sizeof(Slot) + 2 * sizeof(std::size_t)), 128 * 1024)),
      pool_budget_(mapped_bytes_), reservation_(add(mapped_bytes_, metadata_bytes_)),
      slots_(slots), free_(slots) {
    std::iota(free_.rbegin(), free_.rend(), 0);
    void* region = mmap(nullptr, mapped_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "map KV arena");
    }
    // Start the FP16-bit objects without faulting or clearing the entire pool.
    storage_ = ::new (region) std::uint16_t[mapped_bytes_ / sizeof(std::uint16_t)];
}

KVArena::~KVArena() {
    munmap(storage_, mapped_bytes_);
}

const KVArena::Slot& KVArena::checked(PageHandle handle) const {
    if (handle.slot >= slots_.size()) {
        throw std::invalid_argument("KV page slot outside arena");
    }
    const auto& slot = slots_[handle.slot];
    if (handle.generation != slot.generation || (!slot.session && !slot.registry)) {
        throw std::invalid_argument("stale KV page handle");
    }
    return slot;
}

Page KVArena::page(PageHandle handle) const noexcept {
    return {handle, storage_ + handle.slot * (bytes_ / sizeof(std::uint16_t))};
}

std::optional<Page> KVArena::acquire() {
    const auto tick = Clock::now();
    const std::lock_guard lock(mutex_);
    if (free_.empty()) {
        ++totals_.failed_allocations;
        totals_.allocation_ms += ms(tick);
        return std::nullopt;
    }
    const PageHandle handle{free_.back(), new_generation()};
    free_.pop_back();
    slots_[handle.slot] = {handle.generation, 1, 0};
    ++totals_.allocations;
    totals_.peak_occupied = std::max(totals_.peak_occupied, slots_.size() - free_.size());
    totals_.allocation_ms += ms(tick);
    return page(handle);
}

Page KVArena::retain(PageHandle handle, PageOwner owner) {
    const std::lock_guard lock(mutex_);
    checked(handle);
    auto& slot = slots_[handle.slot];
    auto& count = owner == PageOwner::session ? slot.session : slot.registry;
    if (count == std::numeric_limits<std::size_t>::max() / 2) {
        throw std::overflow_error("KV reference count exhausted");
    }
    ++count;
    return page(handle);
}

bool KVArena::release(PageHandle handle, PageOwner owner) {
    const auto tick = Clock::now();
    const std::lock_guard lock(mutex_);
    checked(handle);
    auto& slot = slots_[handle.slot];
    auto& count = owner == PageOwner::session ? slot.session : slot.registry;
    if (!count) {
        throw std::invalid_argument("KV page owner has no reference");
    }
    --count;
    const bool reclaimed = !slot.session && !slot.registry;
    if (reclaimed) {
        free_.push_back(handle.slot);
    }
    ++totals_.releases;
    totals_.release_ms += ms(tick);
    return reclaimed;
}

bool KVArena::shared(PageHandle handle) const {
    const std::lock_guard lock(mutex_);
    const auto& slot = checked(handle);
    return slot.registry || slot.session > 1;
}

ArenaMetrics KVArena::metrics() const {
    const std::lock_guard lock(mutex_);
    auto result = totals_;
    result.page_size = tokens_;
    result.page_bytes = bytes_;
    result.capacity = slots_.size();
    result.free_pages = free_.size();
    result.occupied = slots_.size() - free_.size();
    result.pool_bytes = slots_.size() * bytes_;
    result.mapped_bytes = mapped_bytes_;
    result.occupied_bytes = result.occupied * bytes_;
    result.metadata_bytes = metadata_bytes_;
    result.references_per_page.reserve(slots_.size());
    for (const auto& slot : slots_) {
        const auto refs = slot.session + slot.registry;
        result.references_per_page.push_back(refs);
        result.active_references += slot.session;
        result.cached_references += slot.registry;
        result.private_pages += slot.session == 1 && !slot.registry;
        result.shared_pages += slot.session && refs > 1;
        result.inactive_cached_pages += !slot.session && slot.registry;
    }
    const auto page_size = os_page_size();
    std::vector<unsigned char> residency(mapped_bytes_ / page_size);
    if (mincore(storage_, mapped_bytes_, residency.data()) != 0) {
        throw std::system_error(errno, std::generic_category(), "observe KV pool residency");
    }
    result.resident_bytes = std::count_if(residency.begin(), residency.end(),
                                          [](unsigned char value) { return value & 1; }) * page_size;
    return result;
}

}
