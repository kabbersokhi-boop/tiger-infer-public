#pragma once

#include "mapped_file.hpp"

#include <mutex>
#include <optional>
#include <vector>

namespace tiger {

struct PageHandle {
    std::size_t slot{};
    std::uint64_t generation{};
    auto operator<=>(const PageHandle&) const = default;
};

struct Page {
    PageHandle handle;
    std::uint16_t* words{};
};

enum class PageOwner { session, registry };

struct ArenaMetrics {
    std::size_t page_size{}, page_bytes{}, capacity{}, occupied{}, peak_occupied{};
    std::size_t free_pages{}, private_pages{}, shared_pages{}, inactive_cached_pages{};
    std::size_t pool_bytes{}, mapped_bytes{}, resident_bytes{}, occupied_bytes{}, metadata_bytes{};
    std::size_t active_references{}, cached_references{}, allocations{}, releases{}, failed_allocations{};
    double allocation_ms{}, release_ms{};
    std::vector<std::size_t> references_per_page;
};

class KVArena {
public:
    static constexpr std::size_t byte_ceiling = 256'000'000;
    KVArena(std::size_t tokens_per_page, std::size_t bytes_per_token, std::size_t slots);
    ~KVArena();
    KVArena(const KVArena&) = delete;
    KVArena& operator=(const KVArena&) = delete;

    std::optional<Page> acquire();
    Page retain(PageHandle handle, PageOwner owner);
    bool release(PageHandle handle, PageOwner owner);
    bool shared(PageHandle handle) const;
    ArenaMetrics metrics() const;
    std::size_t page_size() const noexcept { return tokens_; }
    std::size_t page_bytes() const noexcept { return bytes_; }

private:
    struct Slot {
        std::uint64_t generation{};
        std::size_t session{}, registry{};
    };

    class PoolBudget {
    public:
        explicit PoolBudget(std::size_t bytes);
        ~PoolBudget();
        PoolBudget(const PoolBudget&) = delete;
        PoolBudget& operator=(const PoolBudget&) = delete;
    private:
        std::size_t bytes_;
    };

    const Slot& checked(PageHandle handle) const;
    Page page(PageHandle handle) const noexcept;

    std::size_t tokens_, bytes_, mapped_bytes_, metadata_bytes_;
    PoolBudget pool_budget_;
    MemoryReservation reservation_;
    mutable std::mutex mutex_;
    std::vector<Slot> slots_;
    std::vector<std::size_t> free_;
    std::uint16_t* storage_{};
    ArenaMetrics totals_;
};

}
