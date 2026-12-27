#include "prefix_cache.hpp"
#include "inference_error.hpp"
#include "gguf_reader.hpp"
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace tiger {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::size_t slots(std::size_t page_size, std::size_t requested, std::size_t capacity) {
    if (page_size != 8 && page_size != 16 && page_size != 32) {
        throw std::invalid_argument("KV page size must be 8, 16 or 32");
    }
    return requested ? requested : gguf_detail::add(kv_blocks_for(capacity, page_size), 8);
}

std::size_t checked_capacity(const std::shared_ptr<const Model>& model, std::size_t capacity) {
    if (!model || capacity == 0 || capacity > kv_context_limit || capacity > model->config().context) {
        throw std::invalid_argument("cache runtime capacity exceeds supported model context");
    }
    return capacity;
}

std::size_t registry_bytes(std::size_t entries, std::size_t tokens, std::size_t page,
                           std::size_t entry_size) {
    using gguf_detail::add;
    using gguf_detail::multiply;
    if (entries > 64) {
        throw std::invalid_argument("at most 64 prefix entries are supported");
    }
    const auto ids = multiply(tokens, sizeof(std::uint32_t));
    const auto pages = multiply(tokens / page, sizeof(PageHandle));
    return add(65536, multiply(entries, add(add(entry_size, ids), pages)));
}

}

PrefixKey prefix_key(Kernel body, Kernel head, std::string_view name) {
    if (name.empty() || name.size() > 64 || name.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("cache namespace must have 1–64 non-NUL bytes");
    }
    PrefixKey result{body, head, {}};
    std::copy(name.begin(), name.end(), result.name.begin());
    return result;
}

CacheRuntime::CacheRuntime(std::shared_ptr<const Model> model, std::size_t page_size,
                           std::size_t pages, std::size_t entries, std::size_t capacity)
    : model_(std::move(model)), context_capacity_(checked_capacity(model_, capacity)),
      arena_(page_size, model_->config().kv_bytes_per_token(), slots(page_size, pages, capacity)),
      registry_reservation_(registry_bytes(entries, capacity, page_size, sizeof(Entry))), entries_(entries) {
    for (auto& entry : entries_) {
        entry.ids.resize(capacity);
        entry.pages.resize(capacity / page_size);
    }
}

CacheRuntime::~CacheRuntime() {
    clear_prefix_cache();
}

CacheRuntime::Entry* CacheRuntime::oldest() {
    Entry* result = nullptr;
    for (auto& entry : entries_) {
        if (entry.length && (!result || entry.used < result->used)) {
            result = &entry;
        }
    }
    return result;
}

void CacheRuntime::erase(Entry& entry) {
    const auto blocks = entry.length / page_size();
    for (std::size_t i = 0; i < blocks; ++i) {
        arena_.release(entry.pages[i], PageOwner::registry);
    }
    entry.length = 0;
}

Page CacheRuntime::allocate() {
    const std::lock_guard lock(mutex_);
    for (std::size_t attempt = 0; attempt <= entries_.size(); ++attempt) {
        if (auto page = arena_.acquire()) {
            return *page;
        }
        auto* entry = oldest();
        if (!entry) {
            break;
        }
        erase(*entry);
        ++counters_.evicted_entries;
    }
    throw CacheExhausted("paged KV arena exhausted by live pages");
}

std::size_t CacheRuntime::attach(const PrefixKey& key, IDs prompt, std::span<Page> out) {
    const auto tick = Clock::now();
    const std::lock_guard lock(mutex_);
    ++counters_.prefix_lookups;
    Entry* best = nullptr;
    std::size_t matched = 0;
    const auto page = page_size();
    const auto limit = prompt.empty() ? 0 : std::min(out.size(), (prompt.size() - 1) / page);
    for (auto& entry : entries_) {
        const auto blocks = std::min(limit, entry.length / page);
        if (blocks <= matched || entry.key != key) {
            continue;
        }
        std::size_t n = 0;
        while (n < blocks &&
               std::ranges::equal(prompt.subspan(n * page, page),
                                  IDs(entry.ids).subspan(n * page, page))) {
            ++n;
        }
        if (n > matched) {
            best = &entry;
            matched = n;
        }
    }
    if (!best) {
        ++counters_.prefix_misses;
        counters_.lookup_ms += elapsed(tick);
        return 0;
    }
    std::size_t pinned = 0;
    try {
        for (; pinned < matched; ++pinned) {
            out[pinned] = arena_.retain(best->pages[pinned], PageOwner::session);
        }
    } catch (...) {
        for (std::size_t i = 0; i < pinned; ++i) {
            arena_.release(out[i].handle, PageOwner::session);
        }
        throw;
    }
    best->used = ++clock_;
    ++counters_.prefix_hits;
    counters_.lookup_ms += elapsed(tick);
    return matched * page;
}

void CacheRuntime::publish(const PrefixKey& key, IDs prompt, std::span<const Page> pages) {
    const auto blocks = prompt.size() / page_size();
    if (prompt.size() > context_capacity_ || blocks > pages.size()) {
        throw std::logic_error("prefix publication exceeds registry geometry");
    }
    if (!blocks || entries_.empty()) {
        return;
    }
    prompt = prompt.first(blocks * page_size());
    const std::lock_guard lock(mutex_);
    Entry* spare = nullptr;
    for (auto& entry : entries_) {
        if (!entry.length) {
            spare = &entry;
        } else if (entry.length == prompt.size() && entry.key == key &&
                   std::ranges::equal(prompt, IDs(entry.ids).first(entry.length))) {
            entry.used = ++clock_;
            return;
        }
    }
    std::size_t pinned = 0;
    try {
        for (; pinned < blocks; ++pinned) {
            arena_.retain(pages[pinned].handle, PageOwner::registry);
        }
    } catch (...) {
        for (std::size_t i = 0; i < pinned; ++i) {
            arena_.release(pages[i].handle, PageOwner::registry);
        }
        throw;
    }
    if (!spare) {
        spare = oldest();
        erase(*spare);
        ++counters_.evicted_entries;
    }
    spare->length = prompt.size();
    spare->used = ++clock_;
    spare->key = key;
    std::ranges::copy(prompt, spare->ids.begin());
    for (std::size_t i = 0; i < blocks; ++i) {
        spare->pages[i] = pages[i].handle;
    }
}

void CacheRuntime::clear_prefix_cache() {
    const std::lock_guard lock(mutex_);
    for (auto& entry : entries_) {
        if (entry.length) {
            erase(entry);
            ++counters_.cleared_entries;
        }
    }
}

std::size_t CacheRuntime::clear_namespace(std::string_view name) {
    const auto key = prefix_key(Kernel::scalar, Kernel::scalar, name);
    const std::lock_guard lock(mutex_);
    std::size_t cleared = 0;
    for (auto& entry : entries_) {
        if (entry.length && entry.key.name == key.name) {
            erase(entry);
            ++cleared;
        }
    }
    counters_.cleared_entries += cleared;
    return cleared;
}

void CacheRuntime::logical_change(std::size_t old, std::size_t now) {
    const std::lock_guard lock(mutex_);
    const auto page = page_size();
    const auto token = arena_.page_bytes() / page;
    const auto tail = [page](auto n) { return (page - n % page) % page; };
    counters_.active_logical_bytes -= old * token;
    counters_.active_logical_bytes += now * token;
    counters_.active_tail_bytes -= tail(old) * token;
    counters_.active_tail_bytes += tail(now) * token;
}

void CacheRuntime::record_cow(std::size_t bytes) {
    const std::lock_guard lock(mutex_);
    ++counters_.cow_pages;
    counters_.cow_bytes += bytes;
}

void CacheRuntime::record_rollback(std::size_t reclaimed, double time) {
    const std::lock_guard lock(mutex_);
    counters_.suffix_pages_reclaimed += reclaimed;
    counters_.rollback_ms += time;
}

void CacheRuntime::record_prefill(std::size_t reused, std::size_t computed) {
    const std::lock_guard lock(mutex_);
    counters_.reused_tokens += reused;
    counters_.recomputed_tokens += computed;
}

CacheMetrics CacheRuntime::metrics() const {
    const std::lock_guard lock(mutex_);
    auto result = counters_;
    result.arena = arena_.metrics();
    result.prefix_capacity = entries_.size();
    result.prefix_entries = std::ranges::count_if(entries_, [](const Entry& entry) { return entry.length != 0; });
    result.registry_bytes = registry_reservation_.bytes();
    result.context_capacity = context_capacity_;
    const auto references = result.arena.active_references + result.arena.cached_references;
    result.shared_reference_bytes = (references - result.arena.occupied) * result.arena.page_bytes;
    return result;
}

}
