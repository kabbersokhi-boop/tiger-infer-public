#pragma once

#include "kv_arena.hpp"
#include "tensor.hpp"
#include "activation_quant.hpp"

#include <array>
#include <memory>
#include <string_view>

namespace tiger {

class Model;
class KVCache;

constexpr std::size_t default_context_capacity = 1024;
constexpr std::size_t kv_context_limit = 2048;

constexpr std::size_t kv_blocks_for(std::size_t tokens, std::size_t page_size) noexcept {
    return tokens / page_size + (tokens % page_size != 0);
}
constexpr std::size_t max_kv_blocks = kv_context_limit / 8;

struct PrefixKey {
    Kernel body{}, head{};
    std::array<char, 64> name{};
    ActivationPolicy activation = ActivationPolicy::fp32;
    auto operator<=>(const PrefixKey&) const = default;
};

PrefixKey prefix_key(Kernel body, Kernel head, std::string_view name);

struct CacheMetrics {
    ArenaMetrics arena;
    std::size_t prefix_entries{}, prefix_capacity{}, prefix_lookups{}, prefix_hits{}, prefix_misses{};
    std::size_t reused_tokens{}, recomputed_tokens{}, evicted_entries{}, cleared_entries{};
    std::size_t active_logical_bytes{}, active_tail_bytes{}, shared_reference_bytes{};
    std::size_t cow_pages{}, cow_bytes{}, suffix_pages_reclaimed{};
    std::size_t registry_bytes{}, context_capacity{};
    double lookup_ms{}, rollback_ms{};
};

// A runtime is bound to one immutable model object and one physical pool.
class CacheRuntime {
public:
    CacheRuntime(std::shared_ptr<const Model> model, std::size_t page_size = 16,
                 std::size_t pages = 0, std::size_t entries = 8,
                 std::size_t context_capacity = default_context_capacity);
    ~CacheRuntime();
    const Model& model() const noexcept { return *model_; }
    std::size_t page_size() const noexcept { return arena_.page_size(); }
    std::size_t context_capacity() const noexcept { return context_capacity_; }
    CacheMetrics metrics() const;
    void clear_prefix_cache();
    std::size_t clear_namespace(std::string_view name);

private:
    friend class KVCache;
    using IDs = std::span<const std::uint32_t>;

    struct Entry {
        std::size_t length{};
        std::uint64_t used{};
        PrefixKey key;
        std::vector<std::uint32_t> ids;
        std::vector<PageHandle> pages;
    };

    Page allocate();
    std::size_t attach(const PrefixKey& key, IDs prompt, std::span<Page> out);
    void publish(const PrefixKey& key, IDs prompt, std::span<const Page> pages);
    void logical_change(std::size_t old, std::size_t now);
    void record_cow(std::size_t bytes);
    void record_rollback(std::size_t reclaimed, double elapsed);
    void record_prefill(std::size_t reused, std::size_t computed);
    void erase(Entry& entry);
    Entry* oldest();

    std::shared_ptr<const Model> model_;
    std::size_t context_capacity_;
    KVArena arena_;
    MemoryReservation registry_reservation_;
    mutable std::mutex mutex_;
    std::vector<Entry> entries_;
    std::uint64_t clock_{};
    CacheMetrics counters_;
};

}
